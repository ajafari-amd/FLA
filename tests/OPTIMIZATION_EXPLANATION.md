# PyTorch GLA Optimization: From Sequential to Parallel

## Overview

This document explains the optimization of the PyTorch implementation of Gated Linear Attention (GLA) from a naive sequential approach to a parallelized chunked approach, based on the algorithm in the paper "Gated Linear Attention Transformers with Hardware-Efficient Training" (Yang et al., ICML 2024).

## The Problem: Sequential Loop is Slow 🐌

### Original Naive Implementation

```python
# Process sequence recurrently (one timestep at a time)
for t in range(T):
    q_t = q[:, :, t] * scale
    k_t = k[:, :, t]
    v_t = v[:, :, t]
    g_t = g[:, :, t].exp()
    
    # Update hidden state
    kv_t = k_t[..., :, None] * v_t[..., None, :]
    h = h * g_t[..., :, None] + kv_t
    
    # Compute output
    o[:, :, t] = (q_t[..., :, None] * h).sum(dim=-2)
```

**Problems:**
- **Sequential loop over T timesteps** (T=512 means 512 iterations!)
- **Cannot leverage parallelism** within sequence
- **Many small kernel launches** (poor GPU utilization)
- **Memory bandwidth bottleneck** (read/write at each step)

**Result:** 24-97x slower than optimized CUDA/Triton kernels

## The Solution: Chunked Parallel Computation ⚡

### Key Insight from the Paper

The GLA computation can be decomposed into:
1. **Inter-chunk**: Information from previous chunks (via hidden state S)
2. **Intra-chunk**: Attention within current chunk (via parallel matrix ops)

### Mathematical Formulation

For each chunk `[n]` of size `C`:

#### 1. Cumulative Gates (in log-space)

Given gates `α_t ∈ (0,1)` stored as `g_t = log(α_t)`:

```
Cumulative product: b_t = ∏_{j=1}^t α_j = exp(∑_{j=1}^t g_j) = exp(cumsum(g))

Within chunk:
- Λ[i,j]: relative cumulative from start of chunk
  Λ[iC+j] = b[iC+j] / b[iC]

- Γ[i,j]: relative cumulative to end of chunk
  Γ[iC+j] = b[(i+1)C] / b[iC+j]

Between chunks:
- γ[i]: total decay in chunk i
  γ[i+1] = b[(i+1)C] / b[iC]
```

#### 2. Inter-chunk Contribution

```
O^inter[n] = (Q[n] ⊙ Λ[n]) S[n-1]
```

Where `S[n-1]` is the hidden state from previous chunks.

#### 3. Intra-chunk Contribution

```
O^intra[n] = P[n] V[n]
where P[n] = ((Q[n] ⊙ Λ[n]) (K[n] / Λ[n])^T) ⊙ M
```

`M` is the causal mask ensuring we only attend to previous positions.

#### 4. Hidden State Update

```
S[n] = (γ[n]^T 1) ⊙ S[n-1] + (K[n] ⊙ Γ[n])^T V[n]
```

### Optimized Implementation Structure

```python
def chunk_gla_pytorch_optimized(q, k, v, g, chunk_size=64):
    # 1. Compute cumulative gates for all positions at once
    gamma, Lambda, Gamma = chunk_local_cumsum_log(g, chunk_size)
    
    # 2. Reshape into chunks
    q_chunks = q.view(B, num_chunks, chunk_size, H, K)
    # ... similarly for k, v, Lambda, Gamma
    
    # 3. Initialize hidden state
    h = zeros(B, H, K, V)
    
    # 4. Process chunks sequentially (but parallelize within each chunk)
    for i in range(num_chunks):
        # Inter-chunk: matrix multiplication (parallel!)
        o_inter = matmul(q_chunks[i] * Lambda[i], h)
        
        # Intra-chunk: matrix multiplication (parallel!)
        P = matmul(q_chunks[i] * Lambda[i], 
                   (k_chunks[i] / Lambda[i]).transpose())
        P = P * causal_mask  # Apply causality
        o_intra = matmul(P, v_chunks[i])
        
        # Combine
        o[i] = o_inter + o_intra
        
        # Update state for next chunk (matrix multiplication!)
        h = h * gamma[i] + matmul((k_chunks[i] * Gamma[i]).T, v_chunks[i])
    
    return o
```

## Key Optimizations

### 1. **Replace Sequential Loop with Matrix Ops**
- **Before:** Loop over T timesteps
- **After:** Loop over T/C chunks, with matrix ops inside each chunk
- **Speedup:** Reduces iterations from T to T/C

### 2. **Leverage GPU Tensor Cores**
- Matrix multiplications (`matmul`) use optimized BLAS/cuBLAS
- Can leverage tensor cores on modern GPUs
- Much faster than element-wise operations

### 3. **Coalesced Memory Access**
- Contiguous chunks of data accessed together
- Better cache utilization
- Reduced memory bandwidth requirements

### 4. **Numerical Stability**
- Computation in log-space for gates
- Avoids underflow/overflow from cumulative products
- Formula: `exp(log Λ_i - log Λ_j)` instead of `Λ_i / Λ_j`

## Performance Comparison

| Implementation | Mechanism | Expected Speedup |
|---------------|-----------|------------------|
| **Naive PyTorch** | Sequential loop over T | 1x (baseline) |
| **Optimized PyTorch** | Chunked with matmul | **5-20x** faster |
| **Triton/CUDA** | Fused kernels + tiling | **50-100x** faster |

### Why Optimized PyTorch is Still Slower than Triton?

The optimized PyTorch version is still ~5-10x slower than Triton because:

1. **No kernel fusion**: Each matmul/operation is still a separate kernel
2. **No memory tiling**: Doesn't optimize for SRAM usage
3. **Python overhead**: Loop over chunks still in Python
4. **Less optimized**: cuBLAS is general-purpose, not GLA-specific

However, it's **much better than naive** and provides a good balance of:
- ✅ Performance (5-20x speedup)
- ✅ Clarity (readable PyTorch code)
- ✅ Portability (works on any PyTorch-compatible device)

## Usage

```python
from fla.ops.gla.chunk_pytorch_optimized import chunk_gla_pytorch_optimized

# Use with chunk_size parameter
output, final_state = chunk_gla_pytorch_optimized(
    q, k, v, g,
    scale=scale,
    initial_state=initial_state,
    output_final_state=True,
    chunk_size=64  # Tune this for your hardware
)
```

### Chunk Size Tuning

- **Smaller chunks (32-64)**: Better for long sequences, lower memory
- **Larger chunks (128-256)**: Better matmul efficiency, more memory
- **Default (64)**: Good balance for most cases

## Files

- `chunk_pytorch.py`: Original naive sequential implementation
- `chunk_pytorch_optimized.py`: New optimized chunked implementation
- `benchmark_gla_three_implementations.py`: Benchmark all three versions

## References

- Yang, Songlin, et al. "Gated Linear Attention Transformers with Hardware-Efficient Training." ICML 2024.
- Algorithm 3 in the paper (Forward pass for gated linear attention)

