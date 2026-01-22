# Rotary GLA Training Guide

## Overview
This guide explains how to train the Rotary GLA model using the PyTorch implementation.

## Files Created

### 1. Model Configuration
**File**: `configs/rotary_gla_340M.json`
- 340M parameter Rotary GLA model configuration
- Uses PyTorch implementation (no Triton kernels)
- Model type: `rotary_gla`

### 2. Training Script
**File**: `train_rotary_gla.sh`
- Bash script for launching training
- Supports DeepSpeed ZeRO-2 and FSDP
- Compatible with multi-node training

### 3. Model Files
**Directory**: `../../fla/models/rotary_gla/`
- `configuration_rotary_gla.py` - Model configuration class
- `modeling_rotary_gla.py` - Model implementation
- `__init__.py` - HuggingFace registration

### 4. Layer Implementation
**File**: `../../fla/layers/rotary_gla.py`
- `RotaryGatedLinearAttention` class
- Uses PyTorch implementation from `fla/ops/gla/chunk_pytorch.py`

## Quick Start

### Basic Training Command

```bash
cd /home/ajafari/projects/HyDRA_all/HyDRA-clean4test/legacy/training

# Train on a single node with 8 GPUs
bash train_rotary_gla.sh \
    data=/path/to/your/dataset \
    cache=/path/to/preprocessed/cache \
    path=/path/to/output/dir \
    gpus=8 \
    batch=32 \
    context=2048 \
    steps=10000 \
    lr=3e-4
```

### Example: Training on Preprocessed Data

```bash
bash train_rotary_gla.sh \
    data=fineweb-edu \
    cache=/workspace/data/fineweb-edu-2048 \
    path=/workspace/checkpoints/rotary_gla_340M_run1 \
    gpus=8 \
    batch=16 \
    update=2 \
    context=2048 \
    steps=50000 \
    warmup=2000 \
    lr=3e-4 \
    save=5000
```

## Configuration Parameters

### Model Parameters
- `model`: Path to model config (default: `configs/rotary_gla_340M.json`)
- `tokenizer`: Tokenizer to use (default: `EleutherAI/gpt-neox-20b`)
- `from_config`: Initialize from config (default: `true`)

### Data Parameters
- `data`: Dataset name or path
- `cache`: Path to preprocessed cache directory
- `context`: Context length (default: `2048`)
- `varlen`: Use variable length sequences (default: `false`)

### Training Parameters
- `lr`: Learning rate (default: `3e-4`)
- `scheduler`: LR scheduler type (default: `cosine_with_min_lr`)
- `epochs`: Number of epochs (default: `1`)
- `steps`: Max training steps (default: `0` = train for full epochs)
- `batch`: Per-device batch size (default: `32`)
- `update`: Gradient accumulation steps (default: `1`)
- `warmup`: Warmup steps (default: `512`)

### Optimizer Parameters
- `optim`: Optimizer (default: `adamw_torch_fused`)
- `decay`: Weight decay (default: `0.01`)
- `beta1`: Adam beta1 (default: `0.9`)
- `beta2`: Adam beta2 (default: `0.95`)
- `norm`: Gradient clipping norm (default: `1.0`)

### System Parameters
- `gpus`: Number of GPUs per node (default: `8`)
- `nodes`: Number of nodes (default: `1`)
- `config`: Accelerate config file (default: `configs/deepspeed.yaml`)
- `seed`: Random seed (default: `42`)

### Checkpointing
- `save`: Save checkpoint every N steps (default: `2048`)
- `limit`: Max checkpoints to keep (default: `1`)
- `checkpoint`: Resume from checkpoint path

### Logging
- `project`: W&B project name (default: `rotary-gla`)
- `type`: Run type/prefix (default: `rotary_gla`)
- `logging`: Log every N steps (default: `32`)

## Multi-Node Training

For multi-node training, specify these additional parameters:

```bash
# On all nodes, run:
bash train_rotary_gla.sh \
    data=/path/to/data \
    cache=/path/to/cache \
    path=/path/to/output \
    nodes=4 \
    gpus=8 \
    rank=0 \  # 0 for master, 1,2,3 for workers
    ip=192.168.1.100 \  # Master node IP
    port=29500
```

## Data Preprocessing

Before training, preprocess your data:

```bash
python preprocess.py \
    --dataset your_dataset_name \
    --tokenizer EleutherAI/gpt-neox-20b \
    --context_length 2048 \
    --output_dir /path/to/cache
```

## Model Architecture

The Rotary GLA 340M model has:
- **Parameters**: ~340M
- **Hidden size**: 1024
- **Layers**: 24
- **Heads**: 4
- **Context length**: 2048 (configurable)
- **Vocabulary**: 32000

### Key Features
- ✅ PyTorch implementation (no Triton compilation needed)
- ✅ Linear complexity O(n) attention
- ✅ Gated recurrent mechanism
- ✅ Easy to modify and extend
- ✅ Compatible with standard HuggingFace training

## Monitoring

### Weights & Biases
By default, training logs to W&B. To disable:
```bash
export WANDB_DISABLED=true
bash train_rotary_gla.sh ...
```

### TensorBoard
Logs are also saved to the output directory and can be viewed with TensorBoard:
```bash
tensorboard --logdir /path/to/output/dir
```

## Performance Notes

### PyTorch vs Triton
- **Speed**: PyTorch implementation is ~2-5x slower than Triton
- **Memory**: Slightly higher memory usage
- **Benefit**: Much easier to understand, modify, and debug

### Recommended Settings
For 340M model on A100 80GB:
- Batch size: 16-32 per GPU
- Gradient accumulation: 1-2
- Context length: 2048
- Effective batch size: ~256-512 sequences

## Troubleshooting

### Out of Memory
- Reduce `batch` size
- Increase `update` (gradient accumulation)
- Reduce `context` length
- Use DeepSpeed ZeRO-2 or ZeRO-3

### Slow Training
- Increase `batch` size if memory allows
- Reduce `workers` if CPU-bound
- Use `varlen=false` for fixed-length sequences

### Model Not Found
Make sure `fla` package is importable:
```bash
export PYTHONPATH=/home/ajafari/projects/HyDRA_all/HyDRA-clean4test:$PYTHONPATH
```

## Next Steps

1. **Add Rotary Embeddings**: Modify `fla/layers/rotary_gla.py` to add RoPE
2. **Experiment**: Try different hyperparameters
3. **Evaluate**: Use evaluation scripts to test model performance
4. **Scale**: Train larger models (1B, 7B) with same script

## Example Training Run

```bash
#!/bin/bash
# Complete training example

cd /home/ajafari/projects/HyDRA_all/HyDRA-clean4test/legacy/training

# Set environment
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_PROJECT=rotary-gla-experiments

# Train
bash train_rotary_gla.sh \
    data=fineweb-edu \
    cache=/data/fineweb-edu-2048 \
    path=/checkpoints/rotary_gla_340M_$(date +%Y%m%d_%H%M%S) \
    gpus=8 \
    batch=16 \
    update=2 \
    context=2048 \
    steps=100000 \
    warmup=2000 \
    lr=3e-4 \
    scheduler=cosine_with_min_lr \
    save=5000 \
    logging=100
```

## Support

For issues or questions:
1. Check the main README: `../../README.md`
2. Review test suite: `../../tests/test_gla_pytorch_vs_triton.py`
3. See implementation: `../../fla/ops/gla/chunk_pytorch.py`

