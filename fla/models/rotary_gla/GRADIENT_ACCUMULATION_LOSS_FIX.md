# Gradient Accumulation Loss Averaging Fix

## Problem
When training the Rotary GLA model with gradient accumulation (`update=2`) on 8 GPUs, the reported loss was **2x higher** than expected:

```
Expected: ~10-12 (similar to normal GLA)
Actual:   ~21 (2x higher)
```

## Root Cause Analysis

The loss value being reported was the **sum** over both:
1. **Number of GPUs (world_size = 8)**
2. **Gradient accumulation steps (update = 2)**

**Total multiplication factor**: 8 × 2 = 16

However, the previous implementation only divided by `world_size`, not by `world_size × gradient_accumulation_steps`.

### Configuration Comparison
- **Normal GLA**: `batch=64, update=1` → loss ~10 ✓
- **Rotary GLA**: `batch=32, update=2` → loss ~21 (should be ~10) ✗

The 2x discrepancy directly corresponds to the `update=2` parameter.

## Solution

Following the user's excellent insight, we now divide the loss by the **effective world size**:

```python
effective_world_size = world_size * gradient_accumulation_steps
loss = loss / effective_world_size
```

### Implementation Details

1. **Added `gradient_accumulation_steps` to model config** (`configuration_rotary_gla.py`):
   ```python
   def __init__(
       self,
       ...,
       gradient_accumulation_steps: int = 1,
       **kwargs,
   ):
       ...
       self.gradient_accumulation_steps = gradient_accumulation_steps
   ```

2. **Updated loss averaging in forward pass** (`modeling_rotary_gla.py`):
   ```python
   # Average loss across GPUs and gradient accumulation steps
   if torch.distributed.is_initialized():
       world_size = torch.distributed.get_world_size()
       gradient_accumulation_steps = getattr(self.config, 'gradient_accumulation_steps', 1)
       effective_world_size = world_size * gradient_accumulation_steps
       if effective_world_size > 1:
           loss = loss / effective_world_size
   ```

3. **Added parameter to model config JSON** (`configs/rotary_gla_340M.json`):
   ```json
   {
     ...,
     "gradient_accumulation_steps": 2,
     ...
   }
   ```

## Why This Matters

In distributed training with gradient accumulation:
- **Without this fix**: Loss is multiplied by (world_size × gradient_accumulation_steps)
- **With this fix**: Loss is properly averaged to reflect the true per-sample loss

### Mathematical Explanation

Given:
- `world_size = 8` (number of GPUs)
- `gradient_accumulation_steps = 2`
- True per-sample loss = `L`

Without fix:
```
Reported loss = L × world_size × gradient_accumulation_steps
               = L × 8 × 2
               = 16L
```

With fix:
```
Reported loss = (L × world_size × gradient_accumulation_steps) / (world_size × gradient_accumulation_steps)
               = L  ✓
```

## Expected Results

After this fix:
- **Initial loss**: ~10-12 (log(vocab_size) = log(32000) ≈ 10.37)
- **Loss properly averaged** across all GPUs and gradient accumulation steps
- **Accurate comparison** with normal GLA and other models

## Training Configuration Note

If you change the `update` parameter in your training script, you must also update the `gradient_accumulation_steps` parameter in the model config JSON file to match:

```bash
# In rotary_gla_run.sh
update=2
```

```json
// In configs/rotary_gla_340M.json
"gradient_accumulation_steps": 2
```

## Files Modified

1. `/home/ajafari/projects/HyDRA_all/fla/fla/models/rotary_gla/configuration_rotary_gla.py`
   - Added `gradient_accumulation_steps` parameter

2. `/home/ajafari/projects/HyDRA_all/fla/fla/models/rotary_gla/modeling_rotary_gla.py`
   - Updated loss averaging to use `effective_world_size = world_size * gradient_accumulation_steps`

3. `/home/ajafari/projects/HyDRA_all/fla/legacy/training/configs/rotary_gla_340M.json`
   - Added `"gradient_accumulation_steps": 2`

## Credit

This fix was identified and suggested by the user who correctly noted that the `update` parameter (gradient accumulation steps) needs to be considered along with `world_size` when averaging the loss.

## Date

January 18, 2026

