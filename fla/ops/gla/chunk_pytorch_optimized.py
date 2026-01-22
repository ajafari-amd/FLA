# Optimized PyTorch implementation of chunk-wise GLA
# Based on Algorithm in "Gated Linear Attention Transformers with Hardware-Efficient Training"
# Uses parallel matrix operations within chunks instead of sequential loops

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def chunk_local_cumsum_log(
    g: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute cumulative sum in log-space for gates within and across chunks.
    
    Args:
        g: [B, T, H, K] log-space forget gates (negative values)
        chunk_size: size of each chunk
    
    Returns:
        gamma: [B, num_chunks, H, K] inter-chunk cumulative gates
        Lambda: [B, T, H, K] intra-chunk cumulative gates from chunk start
        Gamma: [B, T, H, K] intra-chunk cumulative gates to chunk end
    """
    B, T, H, K = g.shape
    num_chunks = (T + chunk_size - 1) // chunk_size
    
    # Pad to multiple of chunk_size
    if T % chunk_size != 0:
        pad_len = num_chunks * chunk_size - T
        g_padded = F.pad(g, (0, 0, 0, 0, 0, pad_len), value=0.0)
    else:
        g_padded = g
    
    # Reshape into chunks: [B, num_chunks, chunk_size, H, K]
    g_chunks = g_padded.view(B, num_chunks, chunk_size, H, K)
    
    # Compute cumulative sum within each chunk (in log space)
    # cumsum(g) gives us log(cumulative product of alphas)
    g_cumsum = torch.cumsum(g_chunks, dim=2)  # [B, num_chunks, chunk_size, H, K]
    
    # Lambda: cumulative from start of chunk (normalized by chunk start)
    # Lambda[i,j] = exp(cumsum(g[0:j+1])) = exp(g_cumsum[j])
    # But we need relative to chunk start, so Lambda[i,j] = exp(g_cumsum[j] - 0) = exp(g_cumsum[j])
    Lambda_chunks = g_cumsum  # Still in log space
    
    # Gamma: cumulative to end of chunk (normalized by current position)
    # Gamma[i,j] = exp(cumsum(g[j+1:end])) = exp(sum(g[j+1:end]))
    # = exp(g_cumsum[end] - g_cumsum[j])
    g_chunk_end = g_cumsum[:, :, -1:, :, :]  # [B, num_chunks, 1, H, K]
    Gamma_chunks = g_chunk_end - g_cumsum  # [B, num_chunks, chunk_size, H, K]
    
    # gamma: inter-chunk decay (total decay in each chunk)
    # gamma[i] = exp(sum of all gates in chunk i) = exp(g_cumsum[end])
    gamma = g_chunk_end.squeeze(2)  # [B, num_chunks, H, K]
    
    # Reshape back
    Lambda = Lambda_chunks.view(B, -1, H, K)[:, :T]  # [B, T, H, K]
    Gamma = Gamma_chunks.view(B, -1, H, K)[:, :T]  # [B, T, H, K]
    
    return gamma, Lambda, Gamma


def chunk_gla_pytorch_optimized(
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
    Optimized PyTorch implementation of chunk-wise GLA using parallel computation within chunks.
    
    Args:
        q: [B, T, H, K] queries
        k: [B, T, H, K] keys  
        v: [B, T, H, V] values
        g: [B, T, H, K] log-space forget gates (negative values)
        scale: attention scale (default: 1/sqrt(K))
        initial_state: [B, H, K, V] initial hidden state
        output_final_state: whether to return final state
        chunk_size: size of each chunk
    
    Returns:
        o: [B, T, H, V] output
        final_state: [B, H, K, V] final hidden state (if output_final_state=True)
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    
    # Store original dtype to convert back later
    orig_dtype = q.dtype
    
    B, T, H, K = q.shape
    V = v.shape[-1]
    num_chunks = (T + chunk_size - 1) // chunk_size
    
    # Convert to float32 for computation
    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    
    # Pad to multiple of chunk_size
    if T % chunk_size != 0:
        pad_len = num_chunks * chunk_size - T
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        g = F.pad(g, (0, 0, 0, 0, 0, pad_len), value=0.0)
        T_padded = num_chunks * chunk_size
    else:
        T_padded = T
    
    # Compute cumulative gates
    gamma, Lambda, Gamma = chunk_local_cumsum_log(g, chunk_size)
    
    # Reshape into chunks: [B, num_chunks, chunk_size, H, K/V]
    q_chunks = q.view(B, num_chunks, chunk_size, H, K)
    k_chunks = k.view(B, num_chunks, chunk_size, H, K)
    v_chunks = v.view(B, num_chunks, chunk_size, H, V)
    Lambda_chunks = Lambda.view(B, num_chunks, chunk_size, H, K)
    Gamma_chunks = Gamma.view(B, num_chunks, chunk_size, H, K)
    
    # Initialize hidden state
    h = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device)
    if initial_state is not None:
        h = h + initial_state.float()
    
    # Output
    o_chunks = []
    
    # Process each chunk
    for i in range(num_chunks):
        # Get chunk data
        q_i = q_chunks[:, i]  # [B, chunk_size, H, K]
        k_i = k_chunks[:, i]  # [B, chunk_size, H, K]
        v_i = v_chunks[:, i]  # [B, chunk_size, H, V]
        Lambda_i = Lambda_chunks[:, i]  # [B, chunk_size, H, K]
        Gamma_i = Gamma_chunks[:, i]  # [B, chunk_size, H, K]
        gamma_i = gamma[:, i]  # [B, H, K]
        
        # Transpose for matmul: [B, H, chunk_size, K/V]
        q_i = q_i.transpose(1, 2)
        k_i = k_i.transpose(1, 2)
        v_i = v_i.transpose(1, 2)
        Lambda_i = Lambda_i.transpose(1, 2)
        Gamma_i = Gamma_i.transpose(1, 2)
        
        # Apply scale to queries
        q_i = q_i * scale
        
        # Inter-chunk contribution: O_inter = (Q ⊙ Λ) S
        # Q ⊙ Λ: [B, H, chunk_size, K], S: [B, H, K, V]
        # Output: [B, H, chunk_size, V]
        q_Lambda = q_i * Lambda_i.exp()  # [B, H, chunk_size, K]
        o_inter = torch.matmul(q_Lambda, h)  # [B, H, chunk_size, V]
        
        # Intra-chunk contribution: O_intra = P V
        # where P = ((Q ⊙ Λ) (K / Λ)^T) ⊙ M
        # In log space: P_ij = Q_i K_j exp(log Λ_i - log Λ_j) for i >= j
        
        # Compute K / Λ using log space: K / Λ = K * exp(-log Λ)
        k_over_Lambda = k_i * (-Lambda_i).exp()  # [B, H, chunk_size, K]
        
        # Compute attention scores: (Q ⊙ Λ) (K / Λ)^T
        # But we need to be careful with log space
        # P_ij = sum_k Q_ik K_jk exp(Lambda_i[k] - Lambda_j[k])
        
        # Simpler approach: compute in a stable way
        # P_ij = exp(log_q_i + log_k_j + log_Lambda_i - log_Lambda_j)
        # But Q and K are not in log space, so we use the formula:
        # P_ij = sum_k Q_ik K_jk exp(Lambda_i[k] - Lambda_j[k])
        
        # For numerical stability, compute:
        # P = (Q ⊙ exp(Λ)) (K ⊙ exp(-Λ))^T ⊙ M
        P = torch.matmul(q_Lambda, k_over_Lambda.transpose(-2, -1))  # [B, H, chunk_size, chunk_size]
        
        # Apply causal mask
        causal_mask = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool))
        P = P.masked_fill(~causal_mask, 0.0)
        
        # Compute intra-chunk output
        o_intra = torch.matmul(P, v_i)  # [B, H, chunk_size, V]
        
        # Combine inter and intra
        o_i = o_inter + o_intra  # [B, H, chunk_size, V]
        
        # Transpose back: [B, chunk_size, H, V]
        o_i = o_i.transpose(1, 2)
        o_chunks.append(o_i)
        
        # Update hidden state for next chunk
        # S = (γ^T 1) ⊙ S + (K ⊙ Γ)^T V
        # γ: [B, H, K], S: [B, H, K, V]
        
        # Decay previous state
        h = h * gamma_i.exp().unsqueeze(-1)  # [B, H, K, V]
        
        # Add new information
        k_Gamma = (k_i * Gamma_i.exp()).transpose(-2, -1)  # [B, H, K, chunk_size]
        kv_contribution = torch.matmul(k_Gamma, v_i)  # [B, H, K, V]
        h = h + kv_contribution
    
    # Concatenate chunks
    o = torch.cat(o_chunks, dim=1)  # [B, T_padded, H, V]
    
    # Remove padding and convert back to original dtype
    o = o[:, :T].to(orig_dtype)
    
    final_state = h if output_final_state else None
    
    return o, final_state

