# Quick Start Guide: Training HyDRA2 vs GatedDeltaNet

## Overview

I've created a complete training setup to compare HyDRA2 against GatedDeltaNet with ~340M parameters each.

## Files Created

### Configuration Files
- `configs/hydra2_340M.json` - HyDRA2 model configuration (~340M params)
- `configs/gated_deltanet_340M.json` - GatedDeltaNet model configuration (~340M params)

### Training Scripts
- `hydra2_run.sh` - Train HyDRA2 on fineweb-edu
- `gated_deltanet_run.sh` - Train GatedDeltaNet on fineweb-edu (baseline)

### Utilities
- `check_model_params.py` - Verify parameter counts and compare architectures
- `compare_models.sh` - Quick verification script
- `TRAINING_README.md` - Comprehensive training documentation

## Quick Verification (Run in Docker)

```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training

# 1. Run comparison script
bash compare_models.sh

# 2. Check parameter counts
python3 check_model_params.py
```

Expected output: Both models should have ~340M parameters

## Training Commands (Run in Docker)

### Train HyDRA2 (340M parameters)
```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training
bash hydra2_run.sh
```

### Train GatedDeltaNet Baseline (340M parameters)
```bash
cd /workspace/projects/HyDRA_all/fla/legacy/training
bash gated_deltanet_run.sh
```

## Model Configurations

Both models use identical training settings:

**Architecture:**
- Hidden size: 1024
- Num heads: 6
- Head dim: 128
- Expand V: 2.0
- Num layers: 24
- Vocab size: 32000
- Total params: ~340M

**Training:**
- Dataset: HuggingFaceFW/fineweb-edu (sample-10BT)
- Tokens: ~10.7B tokens
- Steps: 20,480
- Batch size: 64 per GPU
- Context: 2048 tokens
- GPUs: 8
- Learning rate: 3e-4
- Scheduler: cosine_with_min_lr

## Key Differences: HyDRA2 vs GatedDeltaNet

### HyDRA2
- **Update rule:** `H_i = L_i @ H_{i-1} @ R_i^T + alpha * k @ v^T`
- **Transport:** Cayley transforms (orthogonal/stable)
- **State:** Matrix state per head
- **Cayley rank:** 4 (controls transport expressiveness)

### GatedDeltaNet  
- **Update rule:** Delta rule with exponential decay
- **Transport:** Learned decay factors
- **State:** Vector state per head
- **Beta gating:** Controls memory retention

## Monitoring

Training metrics logged to Weights & Biases:
- Project: `fla`
- Run names: 
  - `hydra2.hydra2_340M-10B`
  - `gated_deltanet.gated_deltanet_340M-10B`

## Expected Timeline

- **Training time:** ~6-12 hours per model on 8 GPUs
- **Checkpoints:** Saved every 2048 steps in `exp/[model_name]/`
- **Total disk space:** ~50GB per model (checkpoints + logs)

## Comparison Metrics

Key metrics to compare:

1. **Training Loss** - Lower is better
2. **Tokens/second** - Higher throughput is better
3. **Memory usage** - Lower is better
4. **Convergence speed** - Faster is better
5. **Final perplexity** - Lower is better

## Customization

Modify training parameters:

```bash
# Train longer
bash hydra2_run.sh steps=40960

# Different learning rate
bash hydra2_run.sh lr=5e-4

# Fewer GPUs
bash hydra2_run.sh gpus=4

# Resume training
bash hydra2_run.sh checkpoint=exp/hydra2_340M-10B/checkpoint-10240
```

## Next Steps

1. **Verify setup:** Run `bash compare_models.sh`
2. **Check parameters:** Run `python3 check_model_params.py`
3. **Start training:** Run both training scripts
4. **Monitor progress:** Watch W&B dashboard
5. **Compare results:** Analyze training curves and metrics

For detailed documentation, see `TRAINING_README.md`.

