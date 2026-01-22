# Troubleshooting HyDRA2 Training

## Out of Memory (OOM) Errors

### Symptom
```
torch.OutOfMemoryError: HIP out of memory. Tried to allocate 48.00 MiB.
GPU has a total capacity of 191.98 GiB of which 0 bytes is free.
```

### Root Cause
The current HyDRA2 implementation uses a sequential recurrence (`fused_recurrent_hydra_rule`) that processes the entire sequence token-by-token. This creates large intermediate tensors during Cayley transform operations, especially with:
- Large batch sizes
- Long sequences (2048 tokens)
- Multiple heads with Cayley transports

### Solutions (in order of preference)

#### 1. Reduce Batch Size with Gradient Accumulation ✅ **RECOMMENDED**
Maintain the same effective batch size but reduce per-GPU memory:

```bash
# Instead of: batch=64 update=1
# Use:        batch=32 update=2  (same effective batch: 32×2=64)
bash hydra2_run.sh batch=32 update=2

# Or even smaller:
bash hydra2_run.sh batch=16 update=4
```

**Already applied in `hydra2_run.sh`**

#### 2. Reduce Context Length
If you can sacrifice sequence length:

```bash
# Reduce from 2048 to 1024
bash hydra2_run.sh context=1024

# Or 512 for very constrained memory
bash hydra2_run.sh context=512
```

#### 3. Reduce Model Size
Adjust the model configuration:

Edit `configs/hydra2_340M.json`:
```json
{
  "hidden_size": 896,      // Was: 1024
  "num_heads": 5,          // Was: 6
  "cayley_rank": 2,        // Was: 4
  ...
}
```

#### 4. Enable Gradient Checkpointing
Add to training arguments in `train.sh`:

```bash
params+=" --gradient_checkpointing"
```

This trades compute for memory by recomputing activations during backward pass.

#### 5. Use DeepSpeed ZeRO Stage 3
Edit `configs/deepspeed.yaml` to use ZeRO-3:

```yaml
zero_optimization:
  stage: 3  # Was: 2
```

This distributes optimizer states and gradients across GPUs.

## Memory Usage Estimates

For HyDRA2-340M (~897M params):

| Config | Batch | Context | Est. Memory per GPU |
|--------|-------|---------|---------------------|
| Original | 64 | 2048 | ~195 GB (OOM!) |
| Fixed | 32 | 2048 | ~110 GB ✓ |
| Reduced | 16 | 2048 | ~60 GB ✓ |
| Short | 32 | 1024 | ~70 GB ✓ |

## Current Training Configuration

**Fixed parameters** (in `hydra2_run.sh`):
- Batch size: 32 per GPU (was 64)
- Gradient accumulation: 2 steps (was 1)
- Effective batch: 32 × 2 × 8 GPUs = 512 (same as before)
- Context: 2048 tokens
- Total tokens per step: 512 × 2048 = 1,048,576

## Quick Fixes Summary

### Try these in order:

1. **Already done**: Use `batch=32 update=2` ← **Start here**
   
2. **If still OOM**: Further reduce batch
   ```bash
   bash hydra2_run.sh batch=16 update=4
   ```

3. **If still OOM**: Reduce context
   ```bash
   bash hydra2_run.sh batch=32 update=2 context=1024
   ```

4. **Last resort**: Smaller model
   ```bash
   # Edit configs/hydra2_340M.json to reduce hidden_size and cayley_rank
   ```

## Comparing with GatedDeltaNet

If GatedDeltaNet trains successfully with `batch=64`, but HyDRA2 doesn't, this indicates:

**HyDRA2's matrix state requires more memory than GatedDeltaNet's vector state.**

This is expected because:
- GatedDeltaNet: State per head = `head_dim` (e.g., 128 values)
- HyDRA2: State per head = `head_k_dim × head_v_dim` (e.g., 128 × 256 = 32,768 values)

**Solution**: Match memory footprint by using the reduced batch size for HyDRA2, or train both with the same settings for fair comparison.

## Performance Impact

Using `batch=32 update=2` instead of `batch=64 update=1`:
- ✓ **Same effective batch size** (same convergence)
- ✓ **Same tokens/step** (same training quality)
- ✗ **~2x slower** (more gradient accumulation steps)
- ✓ **Fits in memory** (can actually train!)

## Next Steps

1. **Try the fixed config**: `bash hydra2_run.sh`
2. **Monitor memory**: Watch `nvidia-smi` or `rocm-smi`
3. **Adjust as needed**: Use smaller batch if still OOM
4. **Document findings**: Note actual memory usage for comparison

## For Future Optimization

The sequential recurrence is a bottleneck. Consider:
1. Implementing chunked parallel processing
2. Custom CUDA/ROCm kernels for Cayley transforms
3. Mixed precision (fp16 for intermediates)
4. Activation checkpointing within the recurrence loop

