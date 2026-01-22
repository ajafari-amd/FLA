
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.hydra2.configuration_hydra2 import Hydra2Config
from fla.models.hydra2.modeling_hydra2 import Hydra2ForCausalLM, Hydra2Model

AutoConfig.register(Hydra2Config.model_type, Hydra2Config, exist_ok=True)
AutoModel.register(Hydra2Config, Hydra2Model, exist_ok=True)
AutoModelForCausalLM.register(Hydra2Config, Hydra2ForCausalLM, exist_ok=True)

__all__ = ['Hydra2Config', 'Hydra2ForCausalLM', 'Hydra2Model']

