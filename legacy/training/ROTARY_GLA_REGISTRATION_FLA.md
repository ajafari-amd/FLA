# RotaryGLA Model Registration in FLA Repository

## Problem
When running training from `/home/ajafari/projects/HyDRA_all/fla`, the RotaryGLA model was not registered even though the model directory existed at `/home/ajafari/projects/HyDRA_all/fla/fla/models/rotary_gla/`.

Error:
```
KeyError: 'rotary_gla'
ValueError: The checkpoint you are trying to load has model type `rotary_gla` but Transformers does not recognize this architecture.
```

## Solution
Added RotaryGLA model registration to the FLA module hierarchy in this repository.

## Changes Made

### 1. `/fla/fla/models/__init__.py`
Added import statement (line 33):
```python
from fla.models.rotary_gla import RotaryGLAConfig, RotaryGLAForCausalLM, RotaryGLAModel
```

Added to `__all__` list (lines 123-125):
```python
'RotaryGLAConfig',
'RotaryGLAForCausalLM',
'RotaryGLAModel',
```

### 2. `/fla/fla/__init__.py`
Added to imports from `fla.models` (lines 73-74):
```python
RotaryGLAForCausalLM,
RotaryGLAModel,
```

Added to `__all__` list (lines 153-154):
```python
"RotaryGLAForCausalLM",
"RotaryGLAModel",
```

## Directory Structure
```
/home/ajafari/projects/HyDRA_all/fla/
├── fla/                              # Main FLA module
│   ├── __init__.py                  # Now exports RotaryGLA
│   ├── models/
│   │   ├── __init__.py              # Now imports RotaryGLA
│   │   └── rotary_gla/
│   │       ├── __init__.py          # Registers with Transformers
│   │       ├── configuration_rotary_gla.py
│   │       └── modeling_rotary_gla.py
│   └── ...
└── legacy/
    └── training/
        ├── rotary_gla_run.sh        # Training script
        └── run.py
```

## How Registration Works

1. **Model-Level Registration** (`fla/models/rotary_gla/__init__.py`):
   ```python
   AutoConfig.register(RotaryGLAConfig.model_type, RotaryGLAConfig, exist_ok=True)
   AutoModel.register(RotaryGLAConfig, RotaryGLAModel, exist_ok=True)
   AutoModelForCausalLM.register(RotaryGLAConfig, RotaryGLAForCausalLM, exist_ok=True)
   ```

2. **Module-Level Import** (`fla/models/__init__.py`):
   - Imports the classes from rotary_gla submodule
   - Exports them in `__all__`

3. **Package-Level Export** (`fla/__init__.py`):
   - Imports from `fla.models`
   - Exports at top level for easy access

4. **Usage in Training** (`run.py`):
   ```python
   import fla  # noqa  # This triggers all registrations
   ```

## Testing
The training script should now successfully recognize the `rotary_gla` model type:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
sh rotary_gla_run.sh
```

The model configuration will be loaded from `configs/rotary_gla_340M.json` and the architecture will be properly recognized.

## Benefits
- ✅ RotaryGLA model is now fully integrated into this FLA repository
- ✅ Consistent with other models (GLA, Hydra, Hydra2, RetNet, etc.)
- ✅ Can be imported directly: `from fla import RotaryGLAForCausalLM`
- ✅ Training scripts work with the local model code
- ✅ Any modifications to the model are immediately reflected

## Note About Two FLA Repositories
This fix was applied to `/home/ajafari/projects/HyDRA_all/fla/`, which is separate from:
- `/home/ajafari/projects/HyDRA_all/HyDRA-clean4test/` (where the same fix was previously applied)

Both repositories now have RotaryGLA properly registered.

