# HyDRA2 OOM Issues and Solutions

## Problem Summary

The training is running into Out of Memory (OOM) errors on 8x AMD MI300x GPUs (192GB each).

### Root Causes Identified:

1. **Model Size Mismatch**: 
   - Target: 340M parameters
   - Original config: **896.8M parameters** (2.64x too large!)
   - Current config (v2): **463M parameters** (1.36x too large)

2. **CRITICAL: Memory-Intensive Implementation**:
   - The `chunk_hydra_rule` is **just a placeholder** that calls `fused_recurrent_hydra_rule`
   - `fused_recurrent_hydra_rule` processes the **entire sequence in one go**, creating massive intermediate tensors
   - For a batch with 1024 tokens, it creates tensors of shape `(B*num_heads*1024, dim1, dim2)` during Cayley transforms
   - Each GPU is consuming **~172 GiB out of 192 GiB**, leaving only 20 GiB margin
   - The OOM happens in the `cayley_apply_lowrank` einsum operation which needs additional temporary memory

3. **Batch Configuration Timeline**:
   - Initial: 32 per device × 8 GPUs × 2048 context = 524,288 tokens per batch
   - Attempt 1: 16 per device × 8 GPUs × 2048 context = 262,144 tokens per batch (OOM)
   - Attempt 2: 8 per device × 8 GPUs × 1024 context = 65,536 tokens per batch (STILL OOM!)
   - With a 900M model, this exceeds GPU memory

## Critical Discovery

**The `chunk_hydra_rule` is NOT actually implemented!** Looking at line 172 of `hydra_rule.py`:

```python
def chunk_hydra_rule(...):
    # Just calls fused_recurrent_hydra_rule - no chunking!
    return fused_recurrent_hydra_rule(...)
```

This means `attn_mode=chunk` and `attn_mode=fused_recurrent` are **identical** - both process all timesteps at once.

## Solutions

### Solution 1: Use Token Mode (RECOMMENDED - Should Fix OOM)

Use `attn_mode=token` which processes **one timestep at a time** in a Python loop. Much slower but uses minimal memory:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_minimal.sh  # Uses token mode + reduced config
```

Key settings:
- `attn_mode=token` ← **Critical for memory**
- `context=512` (reduced from 2048)
- `batch=4` per device
- `update=16` (to maintain same effective batch size)
- Uses `hydra2_340M_v2.json` (463M params)

### Solution 2: Use Correctly Sized Model (If Token Mode Still OOMs)

Use the new `hydra2_340M_true.json` config which should be close to 340M parameters:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_v3.sh  # Uses the true 340M config
```

Key changes:
- `hidden_size`: 896 → 768
- `num_hidden_layers`: 20 → 22
- `cayley_rank`: 2 (same)
- `expand_v`: 1.5 (same)
- `hidden_ratio`: 3.5 (same)

### Solution 2: Reduce Memory Footprint (Current Config)

If you want to keep the 897M model:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run.sh  # Already updated with:
  # - batch=16 (reduced from 32)
  # - update=4 (increased from 2)
  # - grad_checkpoint=true (new)
```

### Solution 3: Ultra Low Memory (Smallest Footprint)

For testing or if still encountering OOM:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_lowmem.sh  # Uses:
  # - Smaller model (hydra2_340M_v2: ~463M)
  # - batch=8
  # - update=8
  # - context=1024 (reduced from 2048)
  # - grad_checkpoint=true
```

## Parameter Count Comparison

Run this to verify config sizes:

```bash
cd /home/ajafari/projects/HyDRA_all/fla
python3 legacy/training/check_param_count.py
```

Expected results:
- `hydra2_340M.json`: ~897M (TOO LARGE)
- `hydra2_340M_v2.json`: ~463M (closer)
- `hydra2_340M_true.json`: ~340M (target) ⭐

## Memory Optimization Techniques Used

1. **Gradient Checkpointing** (`grad_checkpoint=true`):
   - Trades compute for memory
   - Recomputes activations during backward pass
   - Can reduce memory by 30-50%

2. **Reduced Batch Size**:
   - Smaller per-device batch (32→16 or 8)
   - Compensated with higher gradient accumulation

3. **Shorter Context**:
   - 2048 → 1024 tokens (in lowmem config)
   - Reduces memory quadratically for attention

4. **Smaller Model Architecture**:
   - Reduced hidden dimensions
   - Fewer layers
   - Lower Cayley rank (4→2)

## Next Steps

1. **Verify the true 340M config**:
   ```bash
   cd /home/ajafari/projects/HyDRA_all/fla
   python3 legacy/training/check_param_count.py
   ```

2. **Try training with the correctly sized model**:
   ```bash
   cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
   bash hydra2_run_v3.sh
   ```

3. **Monitor memory usage** during training:
   - Check GPU memory with `rocm-smi` or `watch -n 1 rocm-smi`
   - Look for peak memory in training logs

4. **If still OOM**, try the lowmem config or reduce batch size further

## Technical Note: Why chunk_hydra_rule Uses So Much Memory

The current implementation of `chunk_hydra_rule` in `/home/ajafari/projects/HyDRA_all/fla/fla/ops/hydra_rule.py` (line 172) simply calls `fused_recurrent_hydra_rule`, which:

1. Processes the sequence sequentially (timestep by timestep)
2. For each timestep, maintains full state matrices: (B, num_heads, head_k_dim, head_v_dim)
   - With your config: (batch, 6, 128, 256) per head state
3. Applies Cayley transforms that create additional intermediate tensors

For a production implementation, this should be replaced with:
- A parallel scan algorithm
- True chunk-wise processing with inter-chunk state propagation
- Custom CUDA/Triton kernels for the Cayley operations

For now, the workaround is to use a smaller model or reduce batch/context size.

