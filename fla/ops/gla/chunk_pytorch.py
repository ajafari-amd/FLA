# PyTorch implementation of chunk-wise GLA
# This is a reference implementation for testing and verification

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def chunk_local_cumsum_pytorch(
    g: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Compute cumulative sum of g within each chunk.
    
    Args:
        g: [B, T, H, K] log-space forget gates
        chunk_size: size of each chunk
    
    Returns:
        g_cumsum: [B, T, H, K] cumulative sum within chunks, reset at chunk boundaries
    """
    B, T, H, K = g.shape
    num_chunks = (T + chunk_size - 1) // chunk_size
    
    # Pad to multiple of chunk_size
    if T % chunk_size != 0:
        pad_len = num_chunks * chunk_size - T
        g_padded = F.pad(g, (0, 0, 0, 0, 0, pad_len))
    else:
        g_padded = g
    
    # Reshape into chunks: [B, num_chunks, chunk_size, H, K]
    g_chunks = g_padded.view(B, num_chunks, chunk_size, H, K)
    
    # Cumsum within each chunk
    g_cumsum = torch.cumsum(g_chunks, dim=2)
    
    # Reshape back
    g_cumsum = g_cumsum.view(B, -1, H, K)[:, :T]
    
    return g_cumsum


def chunk_gla_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    PyTorch implementation of chunk-wise GLA using the naive recurrent approach within chunks
    and across chunks for simplicity and correctness.
    
    Args:
        q: [B, T, H, K] queries
        k: [B, T, H, K] keys  
        v: [B, T, H, V] values
        g: [B, T, H, K] log-space forget gates (negative values)
        scale: attention scale (default: 1/sqrt(K))
        initial_state: [B, H, K, V] initial hidden state
        output_final_state: whether to return final state
        chunk_size: size of each chunk (for compatibility, but we use simpler approach)
    
    Returns:
        o: [B, T, H, V] output
        final_state: [B, H, K, V] final hidden state (if output_final_state=True)
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    
    # Store original dtype to convert back later
    orig_dtype = q.dtype
    
    # Transpose to [B, H, T, K/V] for easier processing
    q = q.transpose(1, 2).float()  # [B, H, T, K]
    k = k.transpose(1, 2).float()  # [B, H, T, K]
    v = v.transpose(1, 2).float()  # [B, H, T, V]
    g = g.transpose(1, 2).float()  # [B, H, T, K]
    
    B, H, T, K = q.shape
    V = v.shape[-1]
    
    # Initialize hidden state
    h = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device)
    if initial_state is not None:
        h = h + initial_state.float()
    
    # Output
    o = torch.zeros(B, H, T, V, dtype=torch.float32, device=q.device)
    
    # Process sequence recurrently (naive but correct approach)
    for t in range(T):
        q_t = q[:, :, t] * scale  # [B, H, K]
        k_t = k[:, :, t]  # [B, H, K]
        v_t = v[:, :, t]  # [B, H, V]
        g_t = g[:, :, t].exp()  # [B, H, K] - exp of log-space gates
        
        # Update hidden state: h[k,v] = g_t[k] * h[k,v] + k_t[k] * v_t[v]
        kv_t = k_t[..., :, None] * v_t[..., None, :]  # [B, H, K, V]
        h = h * g_t[..., :, None] + kv_t  # [B, H, K, V]
        
        # Compute output: o_t[v] = sum_k q_t[k] * h[k, v]
        o[:, :, t] = (q_t[..., :, None] * h).sum(dim=-2)  # [B, H, V]
    
    # Transpose back to [B, T, H, V/K] and convert to original dtype
    o = o.transpose(1, 2).to(orig_dtype)
    
    final_state = h if output_final_state else None
    
    return o, final_state
