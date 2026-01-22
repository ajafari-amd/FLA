# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.rotating_frame_gla.configuration_rotating_frame_gla import RotatingFrameGLAConfig
from fla.models.rotating_frame_gla.modeling_rotating_frame_gla import RotatingFrameGLAForCausalLM, RotatingFrameGLAModel

AutoConfig.register(RotatingFrameGLAConfig.model_type, RotatingFrameGLAConfig, exist_ok=True)
AutoModel.register(RotatingFrameGLAConfig, RotatingFrameGLAModel, exist_ok=True)
AutoModelForCausalLM.register(RotatingFrameGLAConfig, RotatingFrameGLAForCausalLM, exist_ok=True)


__all__ = ['RotatingFrameGLAConfig', 'RotatingFrameGLAForCausalLM', 'RotatingFrameGLAModel']
