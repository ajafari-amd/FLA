
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.hydra.configuration_hydra import HydraConfig
from fla.models.hydra.modeling_hydra import HydraForCausalLM, HydraModel

AutoConfig.register(HydraConfig.model_type, HydraConfig, exist_ok=True)
AutoModel.register(HydraConfig, HydraModel, exist_ok=True)
AutoModelForCausalLM.register(HydraConfig, HydraForCausalLM, exist_ok=True)

__all__ = ['HydraConfig', 'HydraForCausalLM', 'HydraModel']
