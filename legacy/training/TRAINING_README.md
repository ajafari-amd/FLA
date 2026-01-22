# Training Scripts for HyDRA2 vs GatedDeltaNet Comparison

This directory contains training scripts to compare HyDRA2 against GatedDeltaNet on the same dataset and configuration.

## Model Configurations

All models are configured with ~340M parameters for fair comparison:

### HyDRA2-340M (`configs/hydra2_340M.json`)
- Hidden size: 1024
- Num heads: 6 
- Head dim: 128 (key_dim = 768 = 0.75 * 1024)
- Expand V: 2.0 (value_dim = 1536 = 1.5 * 1024)
- Cayley rank: 4
- Num layers: 24
- Vocab size: 32000

**Key Features:**
- Path-dependent matrix state: `H_i = L_i @ H_{i-1} @ R_i^T + alpha * k @ v^T`
- Cayley transports for stable, orthogonal transformations
- Multi-head support with grouped-value attention

### GatedDeltaNet-340M (`configs/gated_deltanet_340M.json`)
- Hidden size: 1024
- Num heads: 6
- Head dim: 128
- Expand V: 2.0
- Num layers: 24
- Vocab size: 32000

**Key Features:**
- Delta rule update with gating
- Short convolutions for local context
- State-of-the-art linear RNN architecture

## Training Dataset

**Dataset:** HuggingFaceFW/fineweb-edu (sample-10BT)
- 10 billion tokens of high-quality educational web text
- Pre-tokenized and cached for efficient training

## Training Configuration

Both models use identical training hyperparameters:

```bash
Learning rate:              3e-4
LR scheduler:               cosine_with_min_lr (min_lr = 0.1 * lr)
Batch size per device:      64
Gradient accumulation:      1
Warmup steps:               1024
Max steps:                  20480
Context length:             2048
Optimizer:                  AdamW (fused)
Weight decay:               0.01
Gradient clipping:          1.0
Precision:                  bfloat16
GPUs:                       8
Nodes:                      1
```

**Total tokens:** ~10.7B tokens (20480 steps × 64 batch × 2048 ctx × 8 GPUs)

## Quick Start

### 1. Check Model Parameters

First, verify that both models have similar parameter counts:

```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training
python3 check_model_params.py
```

This will show:
- Exact parameter counts for each model
- Memory requirements
- Architecture details

### 2. Run Training

#### Train HyDRA2:

```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training
bash hydra2_run.sh
```

Output directory: `exp/hydra2_340M-10B/`

#### Train GatedDeltaNet:

```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training
bash gated_deltanet_run.sh
```

Output directory: `exp/gated_deltanet_340M-10B/`

### 3. Monitor Training

Training metrics are logged to Weights & Biases:
- Project: `fla`
- Run names: 
  - `hydra2.hydra2_340M-10B`
  - `gated_deltanet.gated_deltanet_340M-10B`

Key metrics to monitor:
- **Training loss**: Lower is better
- **Perplexity**: Lower is better (exp(loss))
- **Tokens per second**: Higher is better
- **Memory usage**: Compare efficiency

## Modifying Training Parameters

To adjust training settings, edit the `.sh` files or pass parameters:

```bash
# Train for more steps
bash hydra2_run.sh steps=40960

# Use different learning rate
bash hydra2_run.sh lr=5e-4

# Change batch size
bash hydra2_run.sh batch=32 update=2  # Same effective batch

# Use fewer GPUs
bash hydra2_run.sh gpus=4

# Resume from checkpoint
bash hydra2_run.sh checkpoint=exp/hydra2_340M-10B/checkpoint-10240
```

## Expected Results

### Training Time
- Expected time per step: ~1-2 seconds (depending on hardware)
- Total training time: ~6-12 hours for 20K steps on 8 GPUs

### Performance Comparison

Key metrics to compare between HyDRA2 and GatedDeltaNet:

1. **Final Training Loss**
   - Lower loss indicates better fit to training data
   
2. **Training Efficiency**
   - Tokens/second throughput
   - Memory usage per GPU
   - Steps per second

3. **Loss Curves**
   - Convergence speed
   - Stability (less oscillation is better)
   - Final plateau value

4. **Downstream Tasks** (if evaluated)
   - Language modeling perplexity
   - Zero-shot task performance

## Files Structure

```
legacy/training/
├── configs/
│   ├── hydra2_340M.json              # HyDRA2 model config
│   ├── gated_deltanet_340M.json      # GatedDeltaNet model config
│   ├── delta_net_340M.json           # DeltaNet baseline
│   ├── gla_340M.json                 # GLA baseline
│   └── deepspeed.yaml                # DeepSpeed config (auto-generated)
├── hydra2_run.sh                     # Train HyDRA2
├── gated_deltanet_run.sh             # Train GatedDeltaNet
├── train.sh                          # Main training script
├── run.py                            # Training loop
├── check_model_params.py             # Parameter counting utility
└── TRAINING_README.md                # This file
```

## Troubleshooting

### Out of Memory (OOM)
- Reduce batch size: `batch=32`
- Enable gradient checkpointing (add to config)
- Use smaller context: `context=1024`

### Slow Training
- Check GPU utilization: `nvidia-smi`
- Verify data is cached properly
- Ensure using fused kernels (check config: `fuse_norm=true`)

### NaN Loss
- Reduce learning rate: `lr=1e-4`
- Check for fp16 issues (we use bf16 which is more stable)
- Verify gradient clipping is enabled

### Import Errors
- Ensure FLA is in Python path (handled by `run.py`)
- Check all dependencies are installed

## Notes

1. **Random Seeds**: Both use seed=42 for reproducibility
2. **Checkpointing**: Models save every 2048 steps
3. **Logging**: Metrics logged every 32 steps
4. **Evaluation**: No separate eval set (use separate script for eval)

## Citation

If you use these training scripts or HyDRA2, please cite:

```bibtex
@article{hydra2025,
  title={Path-Dependent Operator Factorization for Sequence Models},
  year={2025}
}
```

