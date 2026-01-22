# Original HyDRA Model Training

## Model Details

**Configuration:** `configs/hydra_340M.json`

- **Parameters:** 342.5M (confirmed!)
- **Architecture:** Original HyDRA with proper chunking
- **Mode:** `chunkwise` with `chunk_size=64`
- **Hidden size:** 1024
- **Layers:** 24
- **State dimensions:** 128×128
- **Cayley rank:** 4

## Key Advantages Over HyDRA2

1. **True Chunk-wise Processing:**
   - Processes **64 tokens at a time** (not the entire sequence!)
   - 16x more memory efficient than hydra2's "chunk" mode (for context=1024)
   - 32x more memory efficient for context=2048

2. **Better Memory Profile:**
   - Original HyDRA: Holds state for 64 tokens per chunk
   - HyDRA2: Holds state for ALL 1024-2048 tokens at once

3. **Proven Implementation:**
   - Uses `HydraChunkwiseAttention` which is the original, tested implementation
   - Not experimental like hydra2

## Training Script

**Location:** `hydra_run.sh`

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra_run.sh
```

**Settings:**
- Batch size: 32 per device
- Context: 2048 tokens
- Gradient accumulation: 2 steps
- Effective batch size: 32 × 8 GPUs × 2 = 512 sequences
- Gradient checkpointing: Enabled
- Total steps: 20,480
- Dataset: fineweb-edu (sample-10BT)

## Expected Memory Usage

With chunk_size=64:
- **Much lower** than hydra2's chunk mode
- Should fit comfortably in 192 GiB per GPU
- Gradient checkpointing will further reduce memory

## WandB Tracking

- Project: `fla`
- Run name: `hydra.hydra_340M-10B`
- URL: Check your WandB dashboard

## Comparison with HyDRA2

| Feature | Original HyDRA | HyDRA2 |
|---------|---------------|--------|
| Chunk size | 64 (configurable) | Entire sequence! |
| Memory efficiency | ✅ Excellent | ❌ Poor |
| Speed | ⚡️ Fast | 🐌 Slow (token) / 💥 OOM (chunk) |
| Implementation | ✅ Mature | ⚠️ Experimental |
| Multi-head | ❌ No | ✅ Yes |
| Parameters | 342.5M | 463M (v2 config) |

## Why This Should Work

The original HyDRA's chunk-wise attention:
1. Processes 64 tokens at a time
2. Carries state between chunks
3. Uses optimized kernels
4. Doesn't accumulate memory across the entire sequence

This is fundamentally different from hydra2's implementation which was trying to process everything at once!

## Monitoring

```bash
# Watch GPU memory
watch -n 1 rocm-smi

# Check training logs
tail -f exp/hydra_340M-10B/training.log
```

## If Successful

Once this works, you can:
1. Compare performance with GatedDeltaNet (use `gated_deltanet_run.sh`)
2. Tune hyperparameters
3. Scale up model size if desired
4. Consider porting the chunking logic to HyDRA2 to add multi-head support

## Quick Start

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra_run.sh
```

That's it! The original HyDRA model should train successfully with proper memory management.

