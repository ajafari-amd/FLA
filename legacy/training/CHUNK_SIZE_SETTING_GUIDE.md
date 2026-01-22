# How to Set Chunk Size in HyDRA Models

## Overview

Both the **original HyDRA** and **HyDRA2** implementations support chunk-wise processing with configurable chunk sizes. Here's how to set them:

---

## Original HyDRA Implementation

### Configuration Parameter Name
- **Parameter**: `hydra_chunk_size`
- **Default**: 128
- **Location**: `fla/models/hydra/configuration_hydra.py`

### 3 Ways to Set Chunk Size

#### **Method 1: In Config File** (Most Common)

Edit your model config JSON file (e.g., `configs/hydra_340M.json`):

```json
{
  "model_type": "hydra",
  "attn_mode": "chunkwise",
  "hydra_chunk_size": 64,
  ...
}
```

#### **Method 2: At Runtime via Training Script** (NEW!)

Override chunk size when running training:

```bash
bash train.sh \
  type=hydra \
  model=configs/hydra_340M.json \
  chunk_size=32 \
  ...
```

This will override whatever is in the config file!

#### **Method 3: In Code**

When creating the model programmatically:

```python
from fla.models import HydraConfig, HydraForCausalLM

config = HydraConfig(
    hydra_chunk_size=64,  # Set here
    attn_mode="chunkwise",
    ...
)
model = HydraForCausalLM(config)
```

---

## HyDRA2 Implementation

### Configuration Parameter Name
- **Parameter**: `chunk_size`
- **Default**: 64
- **Location**: `fla/models/hydra2/configuration_hydra2.py`

### 3 Ways to Set Chunk Size

#### **Method 1: In Config File**

Edit your model config JSON file (e.g., `configs/hydra2_340M_v2.json`):

```json
{
  "model_type": "hydra2",
  "chunk_size": 64,
  ...
}
```

#### **Method 2: At Runtime via Training Script**

Override chunk size when running training:

```bash
bash train.sh \
  type=hydra2 \
  model=configs/hydra2_340M_v2.json \
  chunk_size=32 \
  ...
```

#### **Method 3: In Code**

When creating the model programmatically:

```python
from fla.models import Hydra2Config, Hydra2ForCausalLM

config = Hydra2Config(
    chunk_size=64,  # Set here
    ...
)
model = Hydra2ForCausalLM(config)
```

---

## Quick Reference

| Model | Config Parameter | Default | Runtime Override |
|-------|-----------------|---------|------------------|
| **Original HyDRA** | `hydra_chunk_size` | 128 | `chunk_size=N` ✅ |
| **HyDRA2** | `chunk_size` | 64 | `chunk_size=N` ✅ |

---

## Examples

### Original HyDRA with chunk_size=32

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training

# Edit hydra_run.sh to add chunk_size parameter
bash train.sh \
  type=hydra \
  model=configs/hydra_340M.json \
  chunk_size=32 \
  batch=64 \
  context=2048 \
  ...
```

Or directly in `hydra_run.sh`:

```bash
bash train.sh \
  type=hydra \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=64 \
  update=1 \
  warmup=1024 \
  steps=20480 \
  context=2048 \
  chunk_size=32 \
  gpus=8 \
  ...
```

### HyDRA2 with chunk_size=32

```bash
# In hydra2_run_463M_test.sh
bash train.sh \
  type=hydra2 \
  model=configs/hydra2_340M_v2.json \
  chunk_size=32 \
  batch=128 \
  context=2048 \
  ...
```

---

## Choosing the Right Chunk Size

### Memory vs Speed Trade-off

| Chunk Size | Memory Usage | Speed | When to Use |
|------------|-------------|-------|-------------|
| **16-32** | Low ⬇️ | Slow 🐌 | Limited GPU memory |
| **64** (default) | Medium ➡️ | Fast ⚡ | **Recommended** |
| **128-256** | High ⬆️ | Very Fast 🚀 | High-memory GPUs |

### Recommendations

- **8-16GB GPU**: `chunk_size=16` or `32`
- **24-48GB GPU**: `chunk_size=64` (default)
- **80GB+ GPU (A100/H100)**: `chunk_size=128` or `256`
- **MI300X (192GB)**: `chunk_size=64` to `128` (safer)

### Impact on Training

1. **Smaller chunk_size**:
   - ✅ Lower memory usage
   - ✅ Can fit larger batches
   - ❌ Slower training per step
   - ❌ More kernel launches

2. **Larger chunk_size**:
   - ✅ Faster training per step
   - ✅ Better GPU utilization
   - ❌ Higher memory usage
   - ❌ May cause OOM

---

## Current Settings

### Original HyDRA (`hydra_340M.json`)
```json
"hydra_chunk_size": 64
```

### HyDRA2 (`hydra2_340M_v2.json`)
```json
"chunk_size": 64
```

Both use **64** as the default, which is a good balance for most GPUs!

---

## Troubleshooting

### OOM with chunk mode?

Try smaller chunk size:

```bash
bash hydra_run.sh  # Add at line 8 after "bash train.sh"
  chunk_size=32 \  # or 16
  ...
```

### Training too slow?

Try larger chunk size (if memory allows):

```bash
bash hydra_run.sh
  chunk_size=128 \
  ...
```

### How to check what chunk size is being used?

Look in the training logs:

```
INFO - __main__ - Overriding hydra_chunk_size from 64 to 32
```

Or check WandB config after training starts.

---

## Summary

✅ **Original HyDRA**: Use `hydra_chunk_size` in config or `chunk_size=N` at runtime  
✅ **HyDRA2**: Use `chunk_size` in config or `chunk_size=N` at runtime  
✅ **Default**: 64 for both (good balance)  
✅ **Runtime override**: Now supported for both models!

---

**Last Updated**: After adding runtime chunk_size override support for original HyDRA





