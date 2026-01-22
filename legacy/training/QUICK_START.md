# Quick Start Guide: Training HyDRA2 After OOM Fix

## What Was Wrong

1. Your "340M" model config actually had **896.8M parameters** (2.64x too large!)
2. Even after reducing to 463M params, **STILL OOM** because:
   - The `chunk_hydra_rule` implementation is **just a placeholder**
   - It processes all 1024 tokens at once, creating huge intermediate tensors
   - GPUs max out at ~172 GiB out of 192 GiB

## Quick Solution: Use Token Mode

### Step 1: Start training with token mode (RECOMMENDED)

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_minimal.sh
```

This uses:
- ✅ **`attn_mode=token`** ← Processes one token at a time (low memory!)
- ✅ Gradient checkpointing enabled  
- ✅ Batch size: 4 per device (32 total, but 16x gradient accumulation = 512 effective)
- ✅ Context length: 512 (reduced to fit in memory)
- ✅ Model: 463M params
- ✅ WandB tracking enabled

### Expected Behavior:
- ✅ Should NOT OOM
- ⚠️ Will be **slower** than chunk mode (token-by-token processing in Python loop)
- ✅ Will complete training

## Alternative Options

### If still OOM with v3:

Try the low-memory version:
```bash
bash hydra2_run_lowmem.sh
```
- Smaller model (~463M)
- Reduced batch (8) and context (1024)

### To train the original 897M model:

If you actually want the larger model:
```bash
bash hydra2_run.sh
```
- Uses the 897M config
- Reduced batch size (16)
- Gradient checkpointing enabled

## Monitoring Training

1. **Check GPU memory usage:**
   ```bash
   watch -n 1 rocm-smi
   ```

2. **View WandB dashboard:**
   - Your run should appear at: https://wandb.ai/aref-jafari1-university-of-waterloo/fla

3. **Check training logs:**
   ```bash
   tail -f exp/hydra2_340M-10B-v3/train.log
   ```

## Expected Behavior

With the true 340M config and gradient checkpointing:
- ✅ Should fit in memory on 8x MI300x
- ✅ Effective batch size: 384 (24×8×2 grad accumulation)
- ✅ ~2048 context length
- ⚠️ Slower than without checkpointing (~30% overhead)

## Files Created/Modified

- ✅ `configs/hydra2_340M_true.json` - True ~340M config
- ✅ `hydra2_run_v3.sh` - Training script for true 340M
- ✅ `hydra2_run_lowmem.sh` - Ultra low-memory option
- ✅ `hydra2_run.sh` - Updated with memory optimizations
- ✅ `check_param_count.py` - Utility to verify config sizes
- ✅ `OOM_SOLUTIONS.md` - Detailed technical explanation

## What's Next

After training starts successfully:
1. Monitor the first few steps to ensure no OOM
2. Check WandB for loss curves
3. Compare with GatedDeltaNet baseline (if you run that too)

For detailed explanations, see `OOM_SOLUTIONS.md`.

