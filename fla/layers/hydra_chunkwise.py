from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fla.layers.hydra import newton_schulz_inverse

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack
    from fla.models.utils import Cache


class ParallelPathMixer(nn.Module):
    """
    Chunk-wise matrix-state mixer following the HyDRA chunkwise draft.

    This implementation keeps state in fp32 for stability and performs
    sequential loops within each chunk (Stage 1/3) and across chunks (Stage 2).
    """

    def __init__(
        self,
        d_model: int,
        m1: int,
        m2: int,
        rank: int,
        chunk_size: int,
        write_gate_bias: float,
        transport_gate_bias: float,
    ):
        super().__init__()
        self.d_model = d_model
        self.m1 = m1
        self.m2 = m2
        self.rank = rank
        self.chunk_size = chunk_size

        self.proj_v = nn.Linear(d_model, m2, bias=False)
        self.proj_k = nn.Linear(d_model, m1, bias=False)
        self.proj_alpha = nn.Linear(d_model, 1)
        nn.init.constant_(self.proj_alpha.bias, write_gate_bias)

        self.proj_q = nn.Linear(d_model, m1, bias=False)
        self.proj_s = nn.Linear(d_model, m2, bias=False)

        self.out_proj = nn.Linear(m2 + m1, d_model)

        self.proj_L_params = nn.Linear(d_model, m2 * rank * 2, bias=False)
        self.proj_R_params = nn.Linear(d_model, m1 * rank * 2, bias=False)

        self.proj_L_gate = nn.Linear(d_model, 1)
        self.proj_R_gate = nn.Linear(d_model, 1)
        nn.init.constant_(self.proj_L_gate.bias, transport_gate_bias)
        nn.init.constant_(self.proj_R_gate.bias, transport_gate_bias)

        self.register_buffer("_I2r", torch.eye(2 * rank), persistent=False)

    def _unpack_PQ(self, uv_params: torch.Tensor, dim: int):
        r = self.rank
        pq = uv_params.reshape(*uv_params.shape[:-1], dim, 2 * r)
        return pq[..., :r], pq[..., r:]

    def _prepare_cayley_op(self, uv_params, gate_logits, dim, I_static, eps=0.0):
        r = self.rank
        P, Q = self._unpack_PQ(uv_params, dim)

        sigma = torch.sigmoid(gate_logits.float()).reshape(*gate_logits.shape[:-1], 1, 1)
        sqrt_sigma = torch.sqrt(torch.clamp(sigma, min=0.0))

        P_ = (P.float() * sqrt_sigma).contiguous()
        Q_ = (Q.float() * sqrt_sigma).contiguous()

        QtP = Q_.transpose(-1, -2) @ P_
        QtQ = Q_.transpose(-1, -2) @ Q_
        PtP = P_.transpose(-1, -2) @ P_
        PtQ = P_.transpose(-1, -2) @ Q_

        top = torch.cat([QtP, QtQ], dim=-1)
        bot = torch.cat([-PtP, -PtQ], dim=-1)
        VtU = torch.cat([top, bot], dim=-2)

        batch_shape = VtU.shape[:-2]
        k_small = 2 * r

        I_small = I_static
        if I_small.device != VtU.device or I_small.dtype != VtU.dtype:
            I_small = I_small.to(device=VtU.device, dtype=VtU.dtype)
        I_small = I_small.view((1,) * len(batch_shape) + (k_small, k_small)).expand(*batch_shape, k_small, k_small)

        M = I_small + VtU
        if eps > 0:
            M = M + eps * I_small

        M_flat = M.reshape(-1, k_small, k_small)
        Minv_flat = newton_schulz_inverse(M_flat, num_iters=6)
        Minv = Minv_flat.reshape(*batch_shape, k_small, k_small)
        return P_, Q_, Minv

    def _cayley_apply_prepared(self, P_, Q_, Minv, X):
        r = P_.shape[-1]
        orig_dtype = X.dtype
        X_ = X.float()

        QtX = Q_.transpose(-1, -2) @ X_
        PtX = P_.transpose(-1, -2) @ X_
        AX = (P_ @ QtX) - (Q_ @ PtX)
        Z = X_ - AX

        QtZ = Q_.transpose(-1, -2) @ Z
        PtZ = P_.transpose(-1, -2) @ Z
        VtZ = torch.cat([QtZ, -PtZ], dim=-2)

        Ysmall = Minv @ VtZ
        Ya, Yb = Ysmall[..., :r, :], Ysmall[..., r:, :]

        UY = (P_ @ Ya) + (Q_ @ Yb)
        Y = Z - UY
        return Y.to(orig_dtype)

    def parallel_scan_and_read(
        self,
        L_params,
        L_gates,
        R_params,
        R_gates,
        v,
        k,
        alpha,
        q,
        s,
        use_checkpoint_stage1: bool = True,
        eps_small_solve: float = 1e-4,
        return_states: bool = False,
    ):
        B, N_total, _ = L_params.shape
        assert N_total % self.chunk_size == 0
        K = N_total // self.chunk_size

        def to_chunks(x):
            return x.reshape(B, K, self.chunk_size, -1)

        Lp, Lg = to_chunks(L_params), to_chunks(L_gates)
        Rp, Rg = to_chunks(R_params), to_chunks(R_gates)
        vc, kc, ac = to_chunks(v), to_chunks(k), to_chunks(alpha)
        qc, sc = to_chunks(q), to_chunks(s)

        I_static = self._I2r
        if I_static.dtype != torch.float32 or I_static.device != Lp.device:
            I_static = I_static.to(device=Lp.device, dtype=torch.float32)

        def stage1_reduce(Lp, Lg, Rp, Rg, vc, kc, ac, I_static):
            state_dtype = torch.float32
            curr_L = torch.eye(self.m2, device=Lp.device, dtype=state_dtype)\
                .reshape(1, 1, self.m2, self.m2).expand(B, K, self.m2, self.m2).clone()
            curr_R = torch.eye(self.m1, device=Rp.device, dtype=state_dtype)\
                .reshape(1, 1, self.m1, self.m1).expand(B, K, self.m1, self.m1).clone()
            curr_H = torch.zeros(B, K, self.m2, self.m1, device=Lp.device, dtype=state_dtype)

            for t in range(self.chunk_size):
                Lop = self._prepare_cayley_op(Lp[:, :, t], Lg[:, :, t], self.m2, I_static, eps=eps_small_solve)
                Rop = self._prepare_cayley_op(Rp[:, :, t], Rg[:, :, t], self.m1, I_static, eps=eps_small_solve)

                curr_L = self._cayley_apply_prepared(*Lop, curr_L)
                curr_R = self._cayley_apply_prepared(*Rop, curr_R)

                wt = (
                    ac[:, :, t].float().unsqueeze(-1)
                    * (vc[:, :, t].float().unsqueeze(-1) @ kc[:, :, t].float().unsqueeze(-2))
                )

                tmp = self._cayley_apply_prepared(*Lop, curr_H)
                tmpT = self._cayley_apply_prepared(*Rop, tmp.transpose(-1, -2))
                curr_H = tmpT.transpose(-1, -2) + wt

            return curr_L, curr_R, curr_H

        if use_checkpoint_stage1:
            chunk_L, chunk_R, chunk_H = checkpoint(
                stage1_reduce, Lp, Lg, Rp, Rg, vc, kc, ac, I_static, use_reentrant=False
            )
        else:
            chunk_L, chunk_R, chunk_H = stage1_reduce(Lp, Lg, Rp, Rg, vc, kc, ac, I_static)

        scan_H_global = torch.empty_like(chunk_H)
        scan_H = chunk_H[:, 0]
        scan_H_global[:, 0] = scan_H
        for ck in range(1, K):
            tmp = chunk_L[:, ck] @ scan_H
            tmp = tmp @ chunk_R[:, ck].transpose(-1, -2)
            scan_H = tmp + chunk_H[:, ck]
            scan_H_global[:, ck] = scan_H

        H_in = torch.zeros_like(scan_H_global)
        H_in[:, 1:] = scan_H_global[:, :-1]

        running_H = H_in
        out_dim = self.m2 + self.m1
        outs = torch.empty((B, K, self.chunk_size, out_dim), device=running_H.device, dtype=torch.float32)
        states = None
        if return_states:
            states = torch.empty((B, K, self.chunk_size, self.m2, self.m1), device=running_H.device, dtype=running_H.dtype)

        for t in range(self.chunk_size):
            Lop = self._prepare_cayley_op(Lp[:, :, t], Lg[:, :, t], self.m2, I_static, eps=eps_small_solve)
            Rop = self._prepare_cayley_op(Rp[:, :, t], Rg[:, :, t], self.m1, I_static, eps=eps_small_solve)

            wt = (
                ac[:, :, t].float().unsqueeze(-1)
                * (vc[:, :, t].float().unsqueeze(-1) @ kc[:, :, t].float().unsqueeze(-2))
            )

            tmp = self._cayley_apply_prepared(*Lop, running_H)
            tmpT = self._cayley_apply_prepared(*Rop, tmp.transpose(-1, -2))
            running_H = tmpT.transpose(-1, -2) + wt

            qt = qc[:, :, t].unsqueeze(-1)
            st = sc[:, :, t].unsqueeze(-1)

            rL = (running_H @ qt.float()).squeeze(-1)
            rR = (running_H.transpose(-1, -2) @ st.float()).squeeze(-1)
            outs[:, :, t, :self.m2] = rL
            outs[:, :, t, self.m2:] = rR
            if states is not None:
                states[:, :, t] = running_H.detach()

        outs = outs.reshape(B, N_total, out_dim)
        if states is None:
            return outs, None
        return outs, states.reshape(B, N_total, self.m2, self.m1)

    def forward(
        self,
        x,
        *,
        bidirectional_readout: bool,
        disable_transport: bool,
        return_states: bool = False,
    ):
        B, N, _ = x.shape

        pad_len = (self.chunk_size - (N % self.chunk_size)) % self.chunk_size
        if pad_len:
            x = F.pad(x, (0, 0, 0, pad_len))
        x = x.contiguous()
        N_pad = x.shape[1]

        v = self.proj_v(x)
        k = self.proj_k(x)
        alpha = torch.sigmoid(self.proj_alpha(x))
        q = self.proj_q(x)
        s = self.proj_s(x)

        L_params = self.proj_L_params(x)
        L_gates = self.proj_L_gate(x)
        R_params = self.proj_R_params(x)
        R_gates = self.proj_R_gate(x)

        if pad_len:
            alpha[:, -pad_len:] = 0.0
            neg_large = torch.finfo(L_gates.dtype).min
            L_gates[:, -pad_len:] = neg_large
            R_gates[:, -pad_len:] = neg_large

        if disable_transport:
            neg_large = torch.finfo(L_gates.dtype).min
            L_gates[:] = neg_large
            R_gates[:] = neg_large

        y_concat, states = self.parallel_scan_and_read(
            L_params, L_gates,
            R_params, R_gates,
            v, k, alpha,
            q, s,
            use_checkpoint_stage1=True,
            eps_small_solve=1e-4,
            return_states=return_states,
        )

        if not bidirectional_readout:
            y_concat[..., self.m2:] = 0.0

        y_concat = y_concat.to(x.dtype)
        y = self.out_proj(y_concat)

        if pad_len:
            y = y[:, :N, :]
            if states is not None:
                states = states[:, :N, :]
        return y, states


class HydraChunkwiseAttention(nn.Module):
    """Chunk-wise HyDRA attention wrapper using the draft parallel scan."""

    def __init__(
        self,
        hidden_size: int,
        state_row_dim: int,
        state_col_dim: int,
        cayley_rank: int,
        chunk_size: int,
        write_gate_bias: float,
        transport_gate_bias: float,
        hydra_linear_no_transport: bool,
        bidrectional_readout: bool,
    ):
        super().__init__()
        self.mixer = ParallelPathMixer(
            d_model=hidden_size,
            m1=state_col_dim,
            m2=state_row_dim,
            rank=cayley_rank,
            chunk_size=chunk_size,
            write_gate_bias=write_gate_bias,
            transport_gate_bias=transport_gate_bias,
        )
        self.hydra_linear_no_transport = hydra_linear_no_transport
        self.bidrectional_readout = bidrectional_readout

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
            if attention_mask.min().item() == 0:
                # Only supports trailing padding; other masks may introduce artifacts.
                pass
        return_states = bool(kwargs.get("return_states", False))
        y, states = self.mixer(
            hidden_states,
            bidirectional_readout=self.bidrectional_readout,
            disable_transport=self.hydra_linear_no_transport,
            return_states=return_states,
        )
        if return_states:
            self._last_states = states
        elif hasattr(self, "_last_states"):
            self._last_states = None
        return y, None, past_key_values
