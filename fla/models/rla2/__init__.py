
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.rla2.configuration_rla2 import RLA2Config
from fla.models.rla2.modeling_rla2 import RLA2ForCausalLM, RLA2Model

AutoConfig.register(RLA2Config.model_type, RLA2Config, exist_ok=True)
AutoModel.register(RLA2Config, RLA2Model, exist_ok=True)
AutoModelForCausalLM.register(RLA2Config, RLA2ForCausalLM, exist_ok=True)


__all__ = ['RLA2Config', 'RLA2ForCausalLM', 'RLA2Model']

