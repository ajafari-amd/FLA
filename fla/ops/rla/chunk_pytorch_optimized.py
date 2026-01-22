# -*- coding: utf-8 -*-
# Copyright (c) 2024-2026

"""
Rotation Linear Attention (RLA) - Optimized PyTorch Implementation

This module implements a chunk-wise parallel version of Rotation Linear
Attention (RLA), a variant of linear attention that replaces the multiplicative
forget gate used in Gated Linear Attention (GLA) with pure phase rotations.

Key differences from GLA:
- Uses rotation operators R_t = Diag(exp(iθ_t)) instead of decay gates G_t
- Maintains complex-valued hidden states that preserve magnitude
- Phase angles θ_t are input-dependent and control oscillatory dynamics
- Outputs are complex-valued and can be projected to real space

The recurrence for a single timestep t and head h is:
    S_t^{(h)} = diag(exp(iθ_t^{(h)})) S_{t-1}^{(h)} + k_t^{(h)T} v_t^{(h)}
    o_t^{(h)} = q_t^{(h)} S_t^{(h)}

Where θ_t^{(h)} is a vector of per-key-dimension phases in radians.

This implementation uses PyTorch's native complex number support and follows
the chunk-wise parallelization strategy from optimized GLA for efficiency.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _chunk_local_cumsum_theta(
    theta: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute cumulative phase sums within and across chunks.

    Given per-timestep phase angles θ of shape [B, T, H, K] (in radians),
    this helper returns three tensors used to parallelize the RLA recurrence:

    - gamma: Inter-chunk phase sums of shape [B, num_chunks, H, K];
      for each chunk it contains the total sum of θ across that chunk.
    - Lambda: Intra-chunk cumulative sums from the start of the chunk,
      shape [B, T, H, K]. Lambda[t] holds the sum of θ from the beginning
      of its chunk up to and including position t.
    - Gamma: Intra-chunk cumulative sums from each position to the end
      of its chunk, shape [B, T, H, K]. Gamma[t] holds the sum of θ from
      t+1 to the end of its chunk.

    The sums are all real-valued. They are later multiplied by i and
    exponentiated to obtain rotation factors.

    Args:
        theta: Real-valued phase angles of shape [B, T, H, K].
        chunk_size: Length of each chunk. The sequence will be padded
            if necessary so that T is divisible by chunk_size.

    Returns:
        gamma: Phase sums for each chunk ([B, num_chunks, H, K]).
        Lambda: Cumulative sums from the start of each chunk ([B, T, H, K]).
        Gamma: Cumulative sums from each position to the end ([B, T, H, K]).
    """
    B, T, H, K = theta.shape
    num_chunks = (T + chunk_size - 1) // chunk_size

    # Pad sequence length to a multiple of chunk_size with zeros (no rotation)
    if T % chunk_size != 0:
        pad_len = num_chunks * chunk_size - T
        theta_padded = F.pad(theta, (0, 0, 0, 0, 0, pad_len))
    else:
        theta_padded = theta

    # Reshape into chunks: [B, num_chunks, chunk_size, H, K]
    theta_chunks = theta_padded.view(B, num_chunks, chunk_size, H, K)

    # Compute cumulative sum within each chunk along the chunk dimension
    # This gives the sum of θ from the start of the chunk to each position (inclusive)
    theta_cumsum = torch.cumsum(theta_chunks, dim=2)

    # Lambda_chunks: cumulative from start of chunk
    Lambda_chunks = theta_cumsum

    # Gamma_chunks: cumulative from position to end of chunk
    # Compute total sum for each chunk and subtract the prefix sums
    theta_chunk_end = theta_cumsum[:, :, -1:, :, :]  # [B, num_chunks, 1, H, K]
    Gamma_chunks = theta_chunk_end - theta_cumsum

    # gamma: sum of θ over each chunk (for inter-chunk rotation)
    gamma = theta_chunk_end.squeeze(2)  # [B, num_chunks, H, K]

    # Reshape Lambda and Gamma back to [B, T, H, K] and remove padding
    Lambda = Lambda_chunks.view(B, -1, H, K)[:, :T]
    Gamma = Gamma_chunks.view(B, -1, H, K)[:, :T]

    return gamma, Lambda, Gamma


def chunk_rla_pytorch_optimized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Chunk-wise Rotation Linear Attention (RLA) - Optimized PyTorch Implementation.

    This function implements a chunk-wise parallel version of the RLA recurrence.
    It accepts real-valued queries q, keys k, values v and per-timestep phase
    angles θ. The hidden state and outputs are complex-valued tensors.

    The chunk size controls the amount of parallelism: within each chunk the
    intra-chunk part of the attention is computed in parallel via matrix
    multiplication, while across chunks the hidden state is propagated
    sequentially.

    Args:
        q: Queries of shape [B, T, H, K] (real).
        k: Keys of shape [B, T, H, K] (real).
        v: Values of shape [B, T, H, V] (real).
        theta: Phase angles (in radians) of shape [B, T, H, K] (real).
        scale: Optional scale factor applied to queries. If None, defaults to 1/sqrt(K).
        initial_state: Optional initial hidden state of shape [B, H, K, V].
            If provided, it is converted to complex with zero imaginary part.
            If omitted, the hidden state is initialized to zero.
        output_final_state: Whether to return the final hidden state.
        chunk_size: Length of each chunk for parallel computation (default: 64).

    Returns:
        o: Complex output tensor of shape [B, T, H, V] (dtype torch.cfloat).
        final_state: Complex hidden state of shape [B, H, K, V] if
            output_final_state is True, otherwise None.

    Example:
        >>> B, T, H, K, V = 2, 128, 4, 64, 64
        >>> q = torch.randn(B, T, H, K)
        >>> k = torch.randn(B, T, H, K)
        >>> v = torch.randn(B, T, H, V)
        >>> theta = torch.randn(B, T, H, K) * 0.1  # Small phase angles
        >>> o, final_state = chunk_rla_pytorch_optimized(q, k, v, theta,
        ...                                               output_final_state=True)
        >>> o.shape
        torch.Size([2, 128, 4, 64])
        >>> o.dtype
        torch.complex64
    """
    # Validate input shapes
    assert q.shape == k.shape, f"q and k must have the same shape, got {q.shape} and {k.shape}"
    assert q.shape[:-1] == v.shape[:-1], "q and v must match in all but the last dimension"
    assert theta.shape == q.shape, f"theta must have the same shape as q, got {theta.shape} and {q.shape}"

    B, T, H, K_dim = q.shape
    V_dim = v.shape[-1]
    num_chunks = (T + chunk_size - 1) // chunk_size

    # Store original dtype for potential later conversion
    orig_dtype = q.dtype

    # Default scale: 1/sqrt(K)
    if scale is None:
        scale = K_dim ** -0.5

    # Convert inputs to float32 for numerical stability
    q = q.float()
    k = k.float()
    v = v.float()
    theta = theta.float()

    # Pad sequence length to multiple of chunk_size
    if T % chunk_size != 0:
        pad_len = num_chunks * chunk_size - T
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        theta = F.pad(theta, (0, 0, 0, 0, 0, pad_len))
        T_padded = num_chunks * chunk_size
    else:
        T_padded = T

    # Compute cumulative sums of θ for each chunk
    gamma, Lambda, Gamma = _chunk_local_cumsum_theta(theta, chunk_size)

    # Reshape into chunks: [B, num_chunks, chunk_size, H, K/V]
    q_chunks = q.view(B, num_chunks, chunk_size, H, K_dim)
    k_chunks = k.view(B, num_chunks, chunk_size, H, K_dim)
    v_chunks = v.view(B, num_chunks, chunk_size, H, V_dim)
    Lambda_chunks = Lambda.view(B, num_chunks, chunk_size, H, K_dim)
    Gamma_chunks = Gamma.view(B, num_chunks, chunk_size, H, K_dim)

    # Initialize complex hidden state [B, H, K, V]
    h = torch.zeros(B, H, K_dim, V_dim, dtype=torch.cfloat, device=q.device)
    if initial_state is not None:
        # Convert initial_state to complex
        h = h + initial_state.float().to(torch.cfloat)

    # List to accumulate chunk outputs
    o_chunks: list[torch.Tensor] = []

    # Precompute causal mask for intra-chunk attention
    causal_mask = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device))

    # Process each chunk
    for i in range(num_chunks):
        # Extract chunk i and transpose to [B, H, chunk_size, K/V]
        q_i = q_chunks[:, i].transpose(1, 2)  # [B, H, chunk_size, K]
        k_i = k_chunks[:, i].transpose(1, 2)  # [B, H, chunk_size, K]
        v_i = v_chunks[:, i].transpose(1, 2)  # [B, H, chunk_size, V] (real)
        Lambda_i = Lambda_chunks[:, i].transpose(1, 2)  # [B, H, chunk_size, K] (real)
        Gamma_i = Gamma_chunks[:, i].transpose(1, 2)  # [B, H, chunk_size, K] (real)
        gamma_i = gamma[:, i]  # [B, H, K] (real)

        # Apply scale to queries
        q_i = q_i * scale  # [B, H, chunk_size, K] real

        # Compute complex exponential factors
        # exp(i * Lambda_i) and exp(-i * Lambda_i)
        phase_forward = torch.exp(1j * Lambda_i)  # [B, H, chunk_size, K] complex
        phase_backward = torch.exp(-1j * Lambda_i)  # [B, H, chunk_size, K] complex

        # Convert q and k to complex and apply phase modulation
        q_Lambda = q_i.to(torch.cfloat) * phase_forward  # [B, H, chunk_size, K] complex
        k_over_Lambda = k_i.to(torch.cfloat) * phase_backward  # [B, H, chunk_size, K] complex

        # Inter-chunk contribution: q_Lambda @ h
        # q_Lambda: [B, H, chunk_size, K], h: [B, H, K, V] -> [B, H, chunk_size, V] complex
        o_inter = torch.matmul(q_Lambda, h)  # [B, H, chunk_size, V] complex

        # Intra-chunk contribution: P @ v_i
        # Compute P = q_Lambda @ k_over_Lambda^T and apply causal mask
        P = torch.matmul(q_Lambda, k_over_Lambda.transpose(-2, -1))  # [B, H, chunk_size, chunk_size] complex
        P = P.masked_fill(~causal_mask, 0)  # Causal mask ensures no future positions

        # v_i is real; convert to complex for matmul
        v_i_complex = v_i.to(torch.cfloat)
        o_intra = torch.matmul(P, v_i_complex)  # [B, H, chunk_size, V] complex

        # Combine inter and intra contributions
        o_i = o_inter + o_intra  # [B, H, chunk_size, V] complex

        # Transpose back to [B, chunk_size, H, V] and append
        o_i = o_i.transpose(1, 2)  # [B, chunk_size, H, V] complex
        o_chunks.append(o_i)

        # Update hidden state for next chunk
        # Inter-chunk rotation: multiply by exp(i * gamma_i)
        gamma_complex = torch.exp(1j * gamma_i)  # [B, H, K] complex
        h = h * gamma_complex.unsqueeze(-1)  # [B, H, K, V] complex

        # Intra-chunk update: sum contributions from positions in the chunk
        # Compute exp(i * Gamma_i) and apply to keys
        phase_gamma = torch.exp(1j * Gamma_i)  # [B, H, chunk_size, K] complex
        k_Gamma = (k_i.to(torch.cfloat) * phase_gamma).transpose(-2, -1)  # [B, H, K, chunk_size] complex
        kv_contribution = torch.matmul(k_Gamma, v_i_complex)  # [B, H, K, V] complex
        h = h + kv_contribution

    # Concatenate chunk outputs and remove any padding
    o = torch.cat(o_chunks, dim=1)  # [B, T_padded, H, V] complex
    o = o[:, :T]  # Crop to original length

    final_state = h if output_final_state else None

    return o, final_state

