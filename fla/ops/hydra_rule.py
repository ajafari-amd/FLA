# Copyright (c) 2025, HyDRA Team

"""
HyDRA update rule implementations.

This module provides optimized kernels for the HyDRA recurrence:
    H_i = L_i @ H_{i-1} @ R_i^T + alpha_i * k_i @ v_i^T

where L_i and R_i are Cayley transforms.
"""

from __future__ import annotations

import torch
from typing import Tuple, Optional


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


def fused_recurrent_hydra_rule(
    q: torch.Tensor,  # (B, T, num_heads, head_k_dim)
    k: torch.Tensor,  # (B, T, num_heads, head_k_dim)
    v: torch.Tensor,  # (B, T, num_heads, head_v_dim)
    s: torch.Tensor,  # (B, T, num_heads, head_k_dim) - for right readout
    alpha: torch.Tensor,  # (B, T, num_heads)
    L_U: Optional[torch.Tensor],  # (B, T, num_heads, head_k_dim, r)
    L_V: Optional[torch.Tensor],  # (B, T, num_heads, head_k_dim, r)
    L_gate: torch.Tensor,  # (B, T, num_heads)
    R_U: Optional[torch.Tensor],  # (B, T, num_heads, head_v_dim, r)
    R_V: Optional[torch.Tensor],  # (B, T, num_heads, head_v_dim, r)
    R_gate: torch.Tensor,  # (B, T, num_heads)
    cayley_rank: int,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Fused recurrent implementation of HyDRA rule.
    
    This is a sequential implementation. For production use, this should be
    replaced with a custom CUDA kernel for efficiency.
    """
    B, T, num_h, head_k_dim = q.shape
    head_v_dim = v.shape[-1]
    
    # Initialize state: (B, num_heads, head_k_dim, head_v_dim)
    if initial_state is None:
        H = q.new_zeros(B, num_h, head_k_dim, head_v_dim)
    else:
        H = initial_state
    
    outputs = []
    for t in range(T):
        # Transport state
        if cayley_rank > 0 and L_U is not None:
            # Left transport: L @ H
            gate_L = torch.sigmoid(L_gate[:, t]).view(B, num_h, 1, 1)
            U_t = L_U[:, t]  # (B, num_h, head_k_dim, r)
            V_t = L_V[:, t]
            H_flat = H.reshape(B * num_h, head_k_dim, head_v_dim)
            U_flat = U_t.reshape(B * num_h, head_k_dim, cayley_rank)
            V_flat = V_t.reshape(B * num_h, head_k_dim, cayley_rank)
            H_L = cayley_apply_lowrank(U_flat, V_flat, H_flat)
            H_L = H_L.reshape(B, num_h, head_k_dim, head_v_dim)
            H = (1 - gate_L) * H + gate_L * H_L
            
            # Right transport: H @ R^T
            gate_R = torch.sigmoid(R_gate[:, t]).view(B, num_h, 1, 1)
            U_t = R_U[:, t]  # (B, num_h, head_v_dim, r)
            V_t = R_V[:, t]
            H_T = H.transpose(2, 3).contiguous()  # (B, num_h, head_v_dim, head_k_dim) - MAKE CONTIGUOUS!
            H_T_flat = H_T.reshape(B * num_h, head_v_dim, head_k_dim)
            U_flat = U_t.reshape(B * num_h, head_v_dim, cayley_rank)
            V_flat = V_t.reshape(B * num_h, head_v_dim, cayley_rank)
            H_R_T = cayley_apply_lowrank(U_flat, V_flat, H_T_flat)
            H_R = H_R_T.reshape(B, num_h, head_v_dim, head_k_dim).transpose(2, 3).contiguous()
            H = (1 - gate_R) * H + gate_R * H_R
        
        # Write: H += alpha * k @ v^T
        k_t = k[:, t]  # (B, num_h, head_k_dim)
        v_t = v[:, t]  # (B, num_h, head_v_dim)
        alpha_t = alpha[:, t].view(B, num_h, 1, 1)
        write = alpha_t * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
        H = H + write
        
        # Read: output = H @ q (left readout)
        q_t = q[:, t]  # (B, num_h, head_k_dim)
        o_t = torch.einsum('bhkv,bhk->bhv', H, q_t)
        outputs.append(o_t)
    
    o = torch.stack(outputs, dim=1)  # (B, T, num_h, head_v_dim)
    
    if output_final_state:
        return o, H
    return o, None


def chunk_hydra_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    alpha: torch.Tensor,
    L_U: Optional[torch.Tensor],
    L_V: Optional[torch.Tensor],
    L_gate: torch.Tensor,
    R_U: Optional[torch.Tensor],
    R_V: Optional[torch.Tensor],
    R_gate: torch.Tensor,
    cayley_rank: int,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Chunk-wise parallel implementation of HyDRA rule.
    
    For now, this falls back to the sequential implementation.
    In production, this should use parallel scan or chunk-wise processing.
    """
    # For now, use the fused recurrent implementation as fallback
    return fused_recurrent_hydra_rule(
        q=q, k=k, v=v, s=s,
        alpha=alpha,
        L_U=L_U, L_V=L_V, L_gate=L_gate,
        R_U=R_U, R_V=R_V, R_gate=R_gate,
        cayley_rank=cayley_rank,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )

