from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from fla.ops.hydra_rule import chunk_hydra_rule, fused_recurrent_hydra_rule
if TYPE_CHECKING:
    from fla.models.utils import Cache
    from transformers.processing_utils import Unpack


def newton_schulz_inverse(matrix: torch.Tensor, num_iters: int = 5, eps: float = 1e-6) -> torch.Tensor:
    """Approximate matrix inverse using the Newton-Schulz iteration."""
    bsz, n, _ = matrix.shape
    eye = torch.eye(n, device=matrix.device, dtype=matrix.dtype).view(1, n, n).expand(bsz, -1, -1)

    norm = matrix.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    scaled = matrix / norm

    X = scaled.transpose(-1, -2)
    for _ in range(num_iters):
        X = X @ (2 * eye - scaled @ X)

    return X / norm


def cayley_apply_lowrank(U: torch.Tensor, V: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """
    Apply the Cayley transform (I - A)(I + A)^{-1} with A = UV^T - VU^T to X.
    Shapes:
        U, V: (B, m, r)
        X:    (B, m, k)
    """
    if U.shape[-1] == 0:
        return X

    B, m, r = U.shape
    _, _, k = X.shape
    rr = 2 * r

    P = torch.cat([U, -V], dim=-1)  # (B, m, 2r)
    Q = torch.cat([V, U], dim=-1)   # (B, m, 2r)

    dtype = X.dtype
    solve_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    P_ = P.to(solve_dtype)
    Q_ = Q.to(solve_dtype)
    X_ = X.to(solve_dtype)

    QtX = torch.einsum("bmr,bmk->brk", Q_, X_)
    QtP = torch.einsum("bmr,bms->brs", Q_, P_)

    I = torch.eye(rr, device=X.device, dtype=solve_dtype).view(1, rr, rr).expand(B, -1, -1)
    Minv = newton_schulz_inverse(I + QtP, num_iters=6) # replaced the torch.linalg.solve(I + QtP, QtX) with Newton-Schulz inverse
    S = torch.matmul(Minv, QtX)

    # S = torch.linalg.solve(I + QtP, QtX)

    Z = X_ - torch.einsum("bmr,brk->bmk", P_, S)
    QtZ = torch.einsum("bmr,bmk->brk", Q_, Z)
    AZ = torch.einsum("bmr,brk->bmk", P_, QtZ)
    Y = Z - AZ
    return Y.to(dtype)


class GatedCayleyTransport(nn.Module):
    """
    Token-conditioned transport: L(x) = (1 - sigma) * I + sigma * Cayley(U(x), V(x)).
    """

    def __init__(self, hidden_size: int, state_dim: int, rank: int, gate_bias: float = -2.5):
        super().__init__()
        self.state_dim = state_dim
        self.rank = rank

        self.to_U = nn.Linear(hidden_size, state_dim * rank, bias=False) if rank > 0 else None
        self.to_V = nn.Linear(hidden_size, state_dim * rank, bias=False) if rank > 0 else None
        self.to_gate = nn.Linear(hidden_size, 1)
        nn.init.constant_(self.to_gate.bias, gate_bias)

        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, token: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B, m, _ = state.shape
        token = self.norm(token)
        sigma = torch.sigmoid(self.to_gate(token)).view(B, 1, 1)

        if self.rank == 0:
            return state

        U = self.to_U(token).view(B, self.state_dim, self.rank)
        V = self.to_V(token).view(B, self.state_dim, self.rank)
        transformed = cayley_apply_lowrank(U, V, state)
        return (1.0 - sigma) * state + sigma * transformed


class HydraAttention(nn.Module):
    """
    Path-dependent matrix-state attention described in
    'Path-Dependent Operator Factorization for Sequence Models'.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        state_row_dim: int = 128,
        state_col_dim: int = 128,
        cayley_rank: int = 4,
        write_gate_bias: float = -1.0,
        transport_gate_bias: float = -2.5,
        mode: str = 'token',
        layer_idx: int | None = None,
        hydra_linear_no_transport: bool = False,
        bidrectional_readout: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.state_row_dim = state_row_dim
        self.state_col_dim = state_col_dim
        self.layer_idx = layer_idx if layer_idx is not None else 0
        self.mode = mode
        self.hydra_linear_no_transport = hydra_linear_no_transport
        self.bidrectional_readout = bidrectional_readout

        self.left_transport = GatedCayleyTransport(hidden_size, state_row_dim, cayley_rank, gate_bias=transport_gate_bias)
        self.right_transport = GatedCayleyTransport(hidden_size, state_col_dim, cayley_rank, gate_bias=transport_gate_bias)

        self.k_proj = nn.Linear(hidden_size, state_row_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, state_col_dim, bias=False)
        self.q_proj = nn.Linear(hidden_size, state_col_dim, bias=False)
        self.s_proj = nn.Linear(hidden_size, state_row_dim, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, 1)
        nn.init.constant_(self.alpha_proj.bias, write_gate_bias)

        self.out_proj = nn.Linear(state_row_dim + state_col_dim, hidden_size, bias=False)

    def _init_state(self, batch_size: int, hidden_states: torch.Tensor, previous_state: torch.Tensor | None) -> torch.Tensor:
        if previous_state is not None:
            if previous_state.device != hidden_states.device or previous_state.dtype != hidden_states.dtype:
                previous_state = previous_state.to(hidden_states.device, dtype=hidden_states.dtype)
            return previous_state
        return hidden_states.new_zeros(batch_size, self.state_row_dim, self.state_col_dim)

    def _transport(self, token: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.hydra_linear_no_transport:
            return state
        state = self.left_transport(token, state)
        state_t = self.right_transport(token, state.transpose(1, 2)).transpose(1, 2)
        return state_t

    def _step(
        self,
        token: torch.Tensor,
        state: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_state = state
        transported = self._transport(token, prev_state)

        k = self.k_proj(token)
        v = self.v_proj(token)
        alpha = torch.sigmoid(self.alpha_proj(token)).view(token.size(0), 1, 1)
        write = alpha * (k.unsqueeze(-1) * v.unsqueeze(-2))

        candidate = transported + write
        state = torch.where(valid_mask, candidate, prev_state)
        state = state.clamp(-1e4, 1e4)

        q = self.q_proj(token).unsqueeze(-1)
        s = self.s_proj(token).unsqueeze(-1)
        read_left = torch.matmul(state, q).squeeze(-1)
        read_right = torch.matmul(state.transpose(1, 2), s).squeeze(-1)
        if self.bidrectional_readout:
            read = torch.cat([read_left, read_right], dim=-1)
        else:
            read = torch.cat([read_left, torch.zeros_like(read_right)], dim=-1)
        return state, read

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            assert attention_mask.dim() == 2, "attention_mask must have shape (batch, seq_len)"

        batch_size, seq_len, _ = hidden_states.shape

        token_mask = None
        if attention_mask is not None:
            token_mask = attention_mask[:, -seq_len:].to(device=hidden_states.device, dtype=torch.bool)
        else:
            token_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=hidden_states.device)

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            try:
                last_state = past_key_values[self.layer_idx]
            except KeyError:
                last_state = None
        state = self._init_state(batch_size, hidden_states, None if last_state is None else last_state.get('recurrent_state'))

        collect_states = bool(kwargs.get("return_states", False))
        state_traces = [] if collect_states else None

        def step_fn(curr_state: torch.Tensor | None, idx: int):
            token = hidden_states[:, idx, :]
            mask = token_mask[:, idx].view(batch_size, 1, 1)
            next_state, read = self._step(token, curr_state, mask)
            if state_traces is not None:
                state_traces.append(next_state.detach())
            mask_out = token_mask[:, idx].view(batch_size, 1).to(read.dtype)
            return next_state, self.out_proj(read) * mask_out

        if self.mode == 'chunk':
            output, state = chunk_hydra_rule(step_fn, state, seq_len)
        elif self.mode == 'fused_recurrent':
            output, state = fused_recurrent_hydra_rule(step_fn, state, seq_len)
        else:
            outputs = []
            for t in range(seq_len):
                state, proj = step_fn(state, t)
                outputs.append(proj)
            output = torch.stack(outputs, dim=1)

        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=state,
                layer_idx=self.layer_idx,
                offset=seq_len,
            )

        if state_traces is not None:
            self._last_states = torch.stack(state_traces, dim=1) if state_traces else None
        elif hasattr(self, "_last_states"):
            self._last_states = None

        return output, None, past_key_values
