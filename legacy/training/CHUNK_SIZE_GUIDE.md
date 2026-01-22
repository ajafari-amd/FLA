# Chunk Size Configuration Guide

## Overview

Chunk size is now **configurable at runtime** via command-line argument! You can experiment with different values without modifying config files.

## How to Use

### Method 1: Command-line Override (Recommended)

Simply add `chunk_size=<value>` to your training script:

```bash
bash train.sh \
  type=hydra2 \
  chunk_size=128 \    # Override chunk size!
  batch=64 \
  context=2048 \
  ...
```

### Method 2: Config File

Set it in the JSON config (will be used as default if not overridden):

```json
{
  "chunk_size": 64,
  ...
}
```

## Chunk Size Trade-offs

| Chunk Size | Memory Usage | Speed | Recommendation |
|------------|--------------|-------|----------------|
| 32 | Very Low | Slow | Only if severely memory constrained |
| 64 | Low | Moderate | **Default** - Safe baseline |
| 128 | Medium | Fast | **Recommended** if memory available |
| 256 | High | Very Fast | Aggressive - may OOM |
| 512 | Very High | Fastest | Only for large GPUs or small batches |

## How It Works

The chunk size determines how many tokens are processed together in each chunk:

- **Smaller chunk size (32-64)**: 
  - Processes fewer tokens at once
  - Lower memory usage
  - More chunk boundaries = slower
  
- **Larger chunk size (128-256)**:
  - Processes more tokens at once
  - Higher memory usage
  - Fewer chunk boundaries = faster

## Finding the Optimal Value

### Step 1: Start Conservative
```bash
chunk_size=64  # Default, safe
```

### Step 2: Monitor Memory
Watch GPU memory usage:
```bash
watch -n 1 rocm-smi
```

### Step 3: Increase Gradually
If memory usage is low (< 70%), try increasing:
```bash
chunk_size=128  # 2x faster
```

### Step 4: Push Further (Optional)
If still low memory:
```bash
chunk_size=256  # 4x faster than default
```

## Example Configurations

### Conservative (Low Memory)
```bash
bash train.sh \
  chunk_size=64 \
  batch=32 \
  context=1024 \
  ...
```

### Balanced (Recommended)
```bash
bash train.sh \
  chunk_size=128 \
  batch=64 \
  context=2048 \
  ...
```

### Aggressive (Fast Training)
```bash
bash train.sh \
  chunk_size=256 \
  batch=96 \
  context=2048 \
  ...
```

## Impact on Training

### Speed Improvement
Relative to chunk_size=64:
- `chunk_size=128`: ~2x faster
- `chunk_size=256`: ~4x faster
- `chunk_size=512`: ~8x faster

### Memory Increase
Relative to chunk_size=64:
- `chunk_size=128`: ~2x more memory
- `chunk_size=256`: ~4x more memory
- `chunk_size=512`: ~8x more memory

## Current Script Settings

**`hydra2_run_463M_test.sh`:** `chunk_size=128`
- Good balance of speed and memory
- Should be ~2x faster than chunk_size=64
- Moderate memory usage

## Tips

1. **Start with 128**: Good default for modern GPUs (192GB)
2. **Increase if memory < 50%**: Try 256
3. **Decrease if OOM**: Try 64 or 32
4. **Adjust with batch size**: Larger chunk_size allows larger batch_size
5. **Context length matters**: Larger context = more chunks = chunk_size matters more

## Troubleshooting

### Too Slow?
✅ Increase chunk_size: `chunk_size=256`
✅ Increase batch size: `batch=128`

### Out of Memory?
✅ Decrease chunk_size: `chunk_size=64`
✅ Decrease batch size: `batch=32`
✅ Enable gradient checkpointing: `grad_checkpoint=true` (already on)

### Best Performance?
Try this combination:
```bash
chunk_size=256
batch=128
context=2048
grad_checkpoint=true
```

Monitor and adjust based on your GPU memory!

---

**Quick Experiment:**
```bash
# Test different chunk sizes
bash train.sh chunk_size=64 ...   # Baseline
bash train.sh chunk_size=128 ...  # 2x faster
bash train.sh chunk_size=256 ...  # 4x faster
```

Pick the largest chunk_size that doesn't OOM! 🚀





