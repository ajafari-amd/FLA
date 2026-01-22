
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.bs_gated_deltanet.configuration_bs_gated_deltanet import BSGatedDeltaNetConfig
from fla.models.bs_gated_deltanet.bs_modeling_gated_deltanet import BSGatedDeltaNetForCausalLM, BSGatedDeltaNetModel

AutoConfig.register(BSGatedDeltaNetConfig.model_type, BSGatedDeltaNetConfig, exist_ok=True)
AutoModel.register(BSGatedDeltaNetConfig, BSGatedDeltaNetModel, exist_ok=True)
AutoModelForCausalLM.register(BSGatedDeltaNetConfig, BSGatedDeltaNetForCausalLM, exist_ok=True)

__all__ = ['BSGatedDeltaNetConfig', 'BSGatedDeltaNetForCausalLM', 'BSGatedDeltaNetModel']

