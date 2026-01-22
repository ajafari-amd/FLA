
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.rotary_gla.configuration_rotary_gla import RotaryGLAConfig
from fla.models.rotary_gla.modeling_rotary_gla import RotaryGLAForCausalLM, RotaryGLAModel

AutoConfig.register(RotaryGLAConfig.model_type, RotaryGLAConfig, exist_ok=True)
AutoModel.register(RotaryGLAConfig, RotaryGLAModel, exist_ok=True)
AutoModelForCausalLM.register(RotaryGLAConfig, RotaryGLAForCausalLM, exist_ok=True)


__all__ = ['RotaryGLAConfig', 'RotaryGLAForCausalLM', 'RotaryGLAModel']
