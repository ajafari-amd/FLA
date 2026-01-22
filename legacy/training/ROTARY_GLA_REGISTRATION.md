# RotaryGLA Model Registration Fix

## Problem
The training script was failing with:
```
KeyError: 'rotary_gla'
ValueError: The checkpoint you are trying to load has model type `rotary_gla` but Transformers does not recognize this architecture.
```

This occurred because the RotaryGLA model wasn't properly exposed through the main FLA module imports, even though it was registered in its own `__init__.py`.

## Solution
Added RotaryGLA model imports and exports to the FLA module hierarchy.

## Changes Made

### 1. `/fla/models/__init__.py`
Added import statement:
```python
from fla.models.rotary_gla import RotaryGLAConfig, RotaryGLAForCausalLM, RotaryGLAModel
```

Added to `__all__` list:
```python
'RotaryGLAConfig',
'RotaryGLAForCausalLM',
'RotaryGLAModel',
```

### 2. `/fla/__init__.py`
Added to imports from `fla.models`:
```python
RotaryGLAForCausalLM,
RotaryGLAModel,
```

Added to `__all__` list:
```python
'RotaryGLAForCausalLM', 'RotaryGLAModel',
```

## How It Works

The registration flow is now:
1. `fla.models.rotary_gla.__init__.py` - Registers the model with Transformers:
   ```python
   AutoConfig.register(RotaryGLAConfig.model_type, RotaryGLAConfig, exist_ok=True)
   AutoModel.register(RotaryGLAConfig, RotaryGLAModel, exist_ok=True)
   AutoModelForCausalLM.register(RotaryGLAConfig, RotaryGLAForCausalLM, exist_ok=True)
   ```

2. `fla.models.__init__.py` - Imports and exports the classes

3. `fla.__init__.py` - Imports and exports at the top level

4. `run.py` - Simply imports `fla`, which triggers all registrations:
   ```python
   import fla  # noqa
   ```

## Testing
The training script should now successfully recognize the `rotary_gla` model type:

```bash
bash train_rotary_gla.sh \
    data=/workspace/projects/HyDRA_all/fla/legacy/training/data/HuggingFaceFW/fineweb-edu \
    cache=/workspace/projects/HyDRA_all/fla/legacy/training/data/fineweb-2048 \
    path=/tmp/test_run \
    gpus=1 \
    batch=4 \
    steps=100
```

The model configuration will be loaded from `configs/rotary_gla_340M.json` and the architecture will be properly recognized.

## Benefits
- ✅ RotaryGLA model is now fully integrated into the FLA module
- ✅ Consistent with how other models (GLA, RetNet, etc.) are registered
- ✅ Model changes in `fla/models/rotary_gla/` are immediately reflected in training (thanks to PYTHONPATH setup)
- ✅ Can be imported directly: `from fla import RotaryGLAForCausalLM`

