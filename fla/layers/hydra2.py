# Copyright (c) 2025, HyDRA Team

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.nn import functional as F

from fla.layers.utils import get_unpad_data, index_first_axis, pad_input
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.hydra_rule import chunk_hydra_rule, fused_recurrent_hydra_rule

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack
    from fla.models.utils import Cache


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
    Minv = newton_schulz_inverse(I + QtP, num_iters=6)
    S = torch.matmul(Minv, QtX)

    Z = X_ - torch.einsum("bmr,brk->bmk", P_, S)
    QtZ = torch.einsum("bmr,bmk->brk", Q_, Z)
    AZ = torch.einsum("bmr,brk->bmk", P_, QtZ)
    Y = Z - AZ
    return Y.to(dtype)


class Hydra2(nn.Module):
    """
    HyDRA2: Path-Dependent Matrix State Attention with Multi-Head Support.
    
    This implementation follows the GatedDeltaNet structure for consistency
    while using the HyDRA update rule: H_i = L_i H_{i-1} R_i^T + alpha_i k_i v_i^T
    
    Similar to GatedDeltaNet, each layer contains around 6*hidden_size*hidden_size parameters.
    
    Parameter allocation when use_gate=True:
        - 0.75 * hidden_size * hidden_size for the q_proj and k_proj each
        - 1.5 * hidden_size * hidden_size for the v_proj, g_proj and o_proj each
        - Others are ignorably small.
        - In total = 0.75 * 2 + 1.5 * 3 = 6 * hidden_size * hidden_size
    NOTE: num_heads * head_dim = 0.75 * hidden_size, please make sure to set the correct num_heads and head_dim.
    
    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            The expansion ratio for the value dim. Default: 2.0.
        head_dim (int, Optional):
            The dimension of each head. Default: 256.
        num_heads (int, Optional):
            The number of heads. Default: 4.
        num_v_heads (int, Optional):
            The number of heads for the value projection, equal to `num_heads` if `None`.
            GVA is applied if `num_v_heads` > `num_heads`. Default: `None`.
        mode (str, Optional):
            Which HyDRA2 kernel to use.
            Currently available: `chunk`, `fused_recurrent`, and `token`.
            Default: `chunk`.
        cayley_rank (int, Optional):
            The rank for the Cayley transform. Default: 4.
        use_gate (bool, Optional):
            Whether to use output gate. Default: `True`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution, only used when `use_short_conv` is `True`. Default: `False`.
        layer_idx (int, Optional):
            The index of the layer. Default: None.
        norm_eps (float, Optional):
            The epsilon value for the normalization layer. Default: 1e-5.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 2,
        head_dim: int = 256,
        num_heads: int = 6,
        num_v_heads: int = None,
        mode: str = 'chunk',
        cayley_rank: int = 4,
        chunk_size: int = 64,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> Hydra2:
        super().__init__()

        self.mode = mode
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.layer_idx = layer_idx
        self.cayley_rank = cayley_rank

        # Consistency check: Ensure expand_v produces integer values
        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by key_dim={self.key_dim}. "
                f"Resulting value_dim would be {self.num_v_heads * self.head_dim * expand_v}, which is invalid for nn.Linear.",
            )
        if self.num_v_heads > self.num_heads and self.num_v_heads % self.num_heads != 0:
            raise ValueError(
                f"num_v_heads={self.num_v_heads} must be divisible by num_heads={self.num_heads}.",
            )

        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for FusedRMSNormGated.",
            )
        assert mode in ['chunk', 'fused_recurrent', 'token'], f"Not supported mode `{mode}`."

        # Projections for keys, values, queries
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        
        # Additional projection for right-side readout (s_proj in paper)
        self.s_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        
        # Write gate (alpha in paper)
        self.alpha_proj = nn.Linear(hidden_size, self.num_v_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, -1.0)

        # Transport parameters: Left and Right Cayley transforms
        # For left transport: operates on key_dim (row dimension)
        self.L_U_proj = nn.Linear(hidden_size, self.num_heads * self.head_k_dim * cayley_rank, bias=False) if cayley_rank > 0 else None
        self.L_V_proj = nn.Linear(hidden_size, self.num_heads * self.head_k_dim * cayley_rank, bias=False) if cayley_rank > 0 else None
        self.L_gate = nn.Linear(hidden_size, self.num_heads, bias=True)
        nn.init.constant_(self.L_gate.bias, -2.5)
        
        # For right transport: operates on head_v_dim (column dimension)
        self.R_U_proj = nn.Linear(hidden_size, self.num_v_heads * self.head_v_dim * cayley_rank, bias=False) if cayley_rank > 0 else None
        self.R_V_proj = nn.Linear(hidden_size, self.num_v_heads * self.head_v_dim * cayley_rank, bias=False) if cayley_rank > 0 else None
        self.R_gate = nn.Linear(hidden_size, self.num_v_heads, bias=True)
        nn.init.constant_(self.R_gate.bias, -2.5)

        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing.",
            )
        
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _apply_cayley_transport(
        self, 
        state: torch.Tensor,  # (B, T, num_heads, m, n)
        U: torch.Tensor,      # (B, T, num_heads, m, r)
        V: torch.Tensor,      # (B, T, num_heads, m, r)
        gate: torch.Tensor,   # (B, T, num_heads)
        side: str = 'left'
    ) -> torch.Tensor:
        """Apply Cayley transport to matrix state."""
        B, T, num_h = state.shape[:3]
        
        if self.cayley_rank == 0:
            return state
        
        gate = torch.sigmoid(gate).view(B, T, num_h, 1, 1)
        
        if side == 'left':
            # Apply left transport: L_i @ H
            # state: (B, T, num_heads, head_k_dim, head_v_dim)
            # U, V: (B, T, num_heads, head_k_dim, r)
            m, n = state.shape[3], state.shape[4]
            state_flat = state.reshape(B * T * num_h, m, n)
            U_flat = U.reshape(B * T * num_h, m, self.cayley_rank)
            V_flat = V.reshape(B * T * num_h, m, self.cayley_rank)
            
            transported = cayley_apply_lowrank(U_flat, V_flat, state_flat)
            transported = transported.reshape(B, T, num_h, m, n)
        else:
            # Apply right transport: H @ R_i^T
            # We do this by transposing, applying left multiplication, and transposing back
            m, n = state.shape[3], state.shape[4]
            state_T = state.transpose(3, 4)  # (B, T, num_h, n, m)
            state_T_flat = state_T.reshape(B * T * num_h, n, m)
            U_flat = U.reshape(B * T * num_h, n, self.cayley_rank)
            V_flat = V.reshape(B * T * num_h, n, self.cayley_rank)
            
            transported_T = cayley_apply_lowrank(U_flat, V_flat, state_T_flat)
            transported = transported_T.reshape(B, T, num_h, n, m).transpose(3, 4)
        
        return (1 - gate) * state + gate * transported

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
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        # change to inference mode.
        mode = 'fused_recurrent' if (q_len <= 64 and not self.training) else self.mode
        if self.training:
            if mode not in ['chunk', 'token']:
                mode = 'chunk'

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]

        cu_seqlens = kwargs.get('cu_seqlens')
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        # Reshape to multi-head format
        q, k = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim), (q, k))
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)
        s = rearrange(self.s_proj(hidden_states), '... (h d) -> ... h d', d=self.head_k_dim)

        # If we have more value heads than key heads, repeat key/query
        if self.num_v_heads > self.num_heads:
            q, k, s = map(lambda x: repeat(x, '... h d -> ... (h g) d', g=self.num_v_heads // self.num_heads), (q, k, s))

        # Get write gate (alpha)
        alpha = self.alpha_proj(hidden_states).sigmoid()  # (B, T, num_v_heads)
        
        # Get transport parameters
        L_gate = self.L_gate(hidden_states)  # (B, T, num_heads or num_v_heads)
        R_gate = self.R_gate(hidden_states)  # (B, T, num_v_heads)
        
        if self.cayley_rank > 0:
            L_U = rearrange(
                self.L_U_proj(hidden_states), 
                '... (h d r) -> ... h d r', 
                h=self.num_v_heads if self.num_v_heads > self.num_heads else self.num_heads,
                r=self.cayley_rank
            )
            L_V = rearrange(
                self.L_V_proj(hidden_states), 
                '... (h d r) -> ... h d r', 
                h=self.num_v_heads if self.num_v_heads > self.num_heads else self.num_heads,
                r=self.cayley_rank
            )
            R_U = rearrange(
                self.R_U_proj(hidden_states), 
                '... (h d r) -> ... h d r', 
                h=self.num_v_heads,
                r=self.cayley_rank
            )
            R_V = rearrange(
                self.R_V_proj(hidden_states), 
                '... (h d r) -> ... h d r', 
                h=self.num_v_heads,
                r=self.cayley_rank
            )
        else:
            L_U = L_V = R_U = R_V = None

        # Run HyDRA recurrence
        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        
        if mode == 'token':
            # Token-by-token recurrence (for inference or debugging)
            o, recurrent_state = self._forward_token_recurrence(
                q, k, v, s, alpha, L_U, L_V, L_gate, R_U, R_V, R_gate,
                initial_state=recurrent_state,
                output_final_state=use_cache,
            )
        elif mode == 'chunk':
            o, recurrent_state = self._forward_chunk_recurrence(
                q, k, v, s, alpha, L_U, L_V, L_gate, R_U, R_V, R_gate,
                chunk_size=self.chunk_size,
                initial_state=recurrent_state,
                output_final_state=use_cache,
            )
        elif mode == 'fused_recurrent':
            o, recurrent_state = fused_recurrent_hydra_rule(
                q=q, k=k, v=v, s=s,
                alpha=alpha,
                L_U=L_U, L_V=L_V, L_gate=L_gate,
                R_U=R_U, R_V=R_V, R_gate=R_gate,
                cayley_rank=self.cayley_rank,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=recurrent_state,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                layer_idx=self.layer_idx,
                offset=q_len,
            )

        if self.use_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        
        if attention_mask is not None:
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        return o, None, past_key_values

    def _forward_chunk_recurrence(
        self, q, k, v, s, alpha, L_U, L_V, L_gate, R_U, R_V, R_gate,
        chunk_size=64, initial_state=None, output_final_state=False
    ):
        """Chunk-wise recurrence implementation for memory efficiency."""
        B, T, num_h = q.shape[:3]
        
        # Pad sequence to multiple of chunk_size
        pad_len = (chunk_size - (T % chunk_size)) % chunk_size
        if pad_len > 0:
            q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad_len))
            v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad_len))
            s = torch.nn.functional.pad(s, (0, 0, 0, 0, 0, pad_len))
            alpha = torch.nn.functional.pad(alpha, (0, 0, 0, pad_len))
            if L_U is not None:
                L_U = torch.nn.functional.pad(L_U, (0, 0, 0, 0, 0, 0, 0, pad_len))
                L_V = torch.nn.functional.pad(L_V, (0, 0, 0, 0, 0, 0, 0, pad_len))
                R_U = torch.nn.functional.pad(R_U, (0, 0, 0, 0, 0, 0, 0, pad_len))
                R_V = torch.nn.functional.pad(R_V, (0, 0, 0, 0, 0, 0, 0, pad_len))
            L_gate = torch.nn.functional.pad(L_gate, (0, 0, 0, pad_len), value=float('-inf'))
            R_gate = torch.nn.functional.pad(R_gate, (0, 0, 0, pad_len), value=float('-inf'))
            # Zero out write gates for padding
            alpha[:, -pad_len:] = 0.0
        
        T_pad = q.shape[1]
        num_chunks = T_pad // chunk_size
        
        # Reshape into chunks: (B, num_chunks, chunk_size, num_h, dim)
        def to_chunks(x):
            return x.reshape(B, num_chunks, chunk_size, *x.shape[2:])
        
        q_c = to_chunks(q)
        k_c = to_chunks(k)
        v_c = to_chunks(v)
        s_c = to_chunks(s)
        alpha_c = to_chunks(alpha)
        
        if L_U is not None:
            L_U_c = to_chunks(L_U)
            L_V_c = to_chunks(L_V)
            R_U_c = to_chunks(R_U)
            R_V_c = to_chunks(R_V)
        else:
            L_U_c = L_V_c = R_U_c = R_V_c = None
            
        L_gate_c = to_chunks(L_gate)
        R_gate_c = to_chunks(R_gate)
        
        # Stage 1: Process within each chunk to get chunk summaries
        chunk_states = []
        for chunk_idx in range(num_chunks):
            # Initialize state for this chunk
            if chunk_idx == 0 and initial_state is not None:
                H = initial_state
            elif chunk_idx == 0:
                H = q.new_zeros(B, num_h, self.head_k_dim, self.head_v_dim)
            else:
                H = chunk_states[-1]  # Use previous chunk's final state
            
            # Process tokens within this chunk
            for t in range(chunk_size):
                # Transport state
                if self.cayley_rank > 0 and L_U_c is not None:
                    # Left transport
                    gate_L = torch.sigmoid(L_gate_c[:, chunk_idx, t]).view(B, num_h, 1, 1)
                    U_t = L_U_c[:, chunk_idx, t]
                    V_t = L_V_c[:, chunk_idx, t]
                    H_flat = H.reshape(B * num_h, self.head_k_dim, self.head_v_dim)
                    U_flat = U_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                    V_flat = V_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                    H_L = cayley_apply_lowrank(U_flat, V_flat, H_flat)
                    H_L = H_L.reshape(B, num_h, self.head_k_dim, self.head_v_dim)
                    H = (1 - gate_L) * H + gate_L * H_L
                    
                    # Right transport
                    gate_R = torch.sigmoid(R_gate_c[:, chunk_idx, t]).view(B, num_h, 1, 1)
                    U_t = R_U_c[:, chunk_idx, t]
                    V_t = R_V_c[:, chunk_idx, t]
                    H_T = H.transpose(2, 3).contiguous()
                    H_T_flat = H_T.reshape(B * num_h, self.head_v_dim, self.head_k_dim)
                    U_flat = U_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                    V_flat = V_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                    H_R_T = cayley_apply_lowrank(U_flat, V_flat, H_T_flat)
                    H_R = H_R_T.reshape(B, num_h, self.head_v_dim, self.head_k_dim).transpose(2, 3).contiguous()
                    H = (1 - gate_R) * H + gate_R * H_R
                
                # Write: H += alpha * k @ v^T
                k_t = k_c[:, chunk_idx, t]
                v_t = v_c[:, chunk_idx, t]
                alpha_t = alpha_c[:, chunk_idx, t].view(B, num_h, 1, 1)
                write = alpha_t * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
                H = H + write
            
            chunk_states.append(H)
        
        # Stage 2: Now do a second pass to compute outputs with correct state
        outputs = []
        for chunk_idx in range(num_chunks):
            # Get initial state for this chunk
            if chunk_idx == 0 and initial_state is not None:
                H = initial_state
            elif chunk_idx == 0:
                H = q.new_zeros(B, num_h, self.head_k_dim, self.head_v_dim)
            else:
                H = chunk_states[chunk_idx - 1]
            
            chunk_outputs = []
            # Process tokens within this chunk
            for t in range(chunk_size):
                # Transport state
                if self.cayley_rank > 0 and L_U_c is not None:
                    # Left transport
                    gate_L = torch.sigmoid(L_gate_c[:, chunk_idx, t]).view(B, num_h, 1, 1)
                    U_t = L_U_c[:, chunk_idx, t]
                    V_t = L_V_c[:, chunk_idx, t]
                    H_flat = H.reshape(B * num_h, self.head_k_dim, self.head_v_dim)
                    U_flat = U_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                    V_flat = V_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                    H_L = cayley_apply_lowrank(U_flat, V_flat, H_flat)
                    H_L = H_L.reshape(B, num_h, self.head_k_dim, self.head_v_dim)
                    H = (1 - gate_L) * H + gate_L * H_L
                    
                    # Right transport
                    gate_R = torch.sigmoid(R_gate_c[:, chunk_idx, t]).view(B, num_h, 1, 1)
                    U_t = R_U_c[:, chunk_idx, t]
                    V_t = R_V_c[:, chunk_idx, t]
                    H_T = H.transpose(2, 3).contiguous()
                    H_T_flat = H_T.reshape(B * num_h, self.head_v_dim, self.head_k_dim)
                    U_flat = U_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                    V_flat = V_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                    H_R_T = cayley_apply_lowrank(U_flat, V_flat, H_T_flat)
                    H_R = H_R_T.reshape(B, num_h, self.head_v_dim, self.head_k_dim).transpose(2, 3).contiguous()
                    H = (1 - gate_R) * H + gate_R * H_R
                
                # Write: H += alpha * k @ v^T
                k_t = k_c[:, chunk_idx, t]
                v_t = v_c[:, chunk_idx, t]
                alpha_t = alpha_c[:, chunk_idx, t].view(B, num_h, 1, 1)
                write = alpha_t * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
                H = H + write
                
                # Read: output = H @ q
                q_t = q_c[:, chunk_idx, t]
                o_t = torch.einsum('bhkv,bhk->bhv', H, q_t)
                chunk_outputs.append(o_t)
            
            outputs.extend(chunk_outputs)
        
        o = torch.stack(outputs, dim=1)  # (B, T_pad, num_h, head_v_dim)
        
        # Remove padding
        if pad_len > 0:
            o = o[:, :T]
        
        if output_final_state:
            return o, chunk_states[-1] if chunk_states else None
        return o, None

    def _forward_token_recurrence(
        self, q, k, v, s, alpha, L_U, L_V, L_gate, R_U, R_V, R_gate,
        initial_state=None, output_final_state=False
    ):
        """Fallback token-by-token recurrence implementation."""
        B, T = q.shape[:2]
        num_h = self.num_v_heads
        
        # Initialize state: (B, num_heads, head_k_dim, head_v_dim)
        if initial_state is None:
            H = q.new_zeros(B, num_h, self.head_k_dim, self.head_v_dim)
        else:
            H = initial_state
        
        outputs = []
        for t in range(T):
            # Transport state
            if self.cayley_rank > 0:
                # Left transport
                gate_L = torch.sigmoid(L_gate[:, t]).view(B, num_h, 1, 1)
                U_t = L_U[:, t]  # (B, num_h, head_k_dim, r)
                V_t = L_V[:, t]
                H_flat = H.reshape(B * num_h, self.head_k_dim, self.head_v_dim)
                U_flat = U_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                V_flat = V_t.reshape(B * num_h, self.head_k_dim, self.cayley_rank)
                H_L = cayley_apply_lowrank(U_flat, V_flat, H_flat)
                H_L = H_L.reshape(B, num_h, self.head_k_dim, self.head_v_dim)
                H = (1 - gate_L) * H + gate_L * H_L
                
                # Right transport
                gate_R = torch.sigmoid(R_gate[:, t]).view(B, num_h, 1, 1)
                U_t = R_U[:, t]  # (B, num_h, head_v_dim, r)
                V_t = R_V[:, t]
                H_T = H.transpose(2, 3).contiguous()  # (B, num_h, head_v_dim, head_k_dim) - MAKE CONTIGUOUS!
                H_T_flat = H_T.reshape(B * num_h, self.head_v_dim, self.head_k_dim)
                U_flat = U_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                V_flat = V_t.reshape(B * num_h, self.head_v_dim, self.cayley_rank)
                H_R_T = cayley_apply_lowrank(U_flat, V_flat, H_T_flat)
                H_R = H_R_T.reshape(B, num_h, self.head_v_dim, self.head_k_dim).transpose(2, 3).contiguous()
                H = (1 - gate_R) * H + gate_R * H_R
            
            # Write: H += alpha * k @ v^T
            k_t = k[:, t]  # (B, num_h, head_k_dim)
            v_t = v[:, t]  # (B, num_h, head_v_dim)
            alpha_t = alpha[:, t].view(B, num_h, 1, 1)
            write = alpha_t * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
            H = H + write
            
            # Read: output = H @ q + H^T @ s
            q_t = q[:, t]  # (B, num_h, head_k_dim)
            s_t = s[:, t]  # (B, num_h, head_k_dim)
            o_L = torch.einsum('bhkv,bhk->bhv', H, q_t)
            o_R = torch.einsum('bhkv,bhk->bhk', H, s_t)
            # For now, just use left readout (can be extended)
            o_t = o_L
            outputs.append(o_t)
        
        o = torch.stack(outputs, dim=1)  # (B, T, num_h, head_v_dim)
        
        if output_final_state:
            return o, H
        return o, None

