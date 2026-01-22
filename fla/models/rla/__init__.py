# -*- coding: utf-8 -*-

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.rla.configuration_rla import RLAConfig
from fla.models.rla.modeling_rla import RLAForCausalLM, RLAModel

AutoConfig.register(RLAConfig.model_type, RLAConfig, exist_ok=True)
AutoModel.register(RLAConfig, RLAModel, exist_ok=True)
AutoModelForCausalLM.register(RLAConfig, RLAForCausalLM, exist_ok=True)


__all__ = ['RLAConfig', 'RLAForCausalLM', 'RLAModel']

