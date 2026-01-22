from __future__ import annotations

import fla  # noqa
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM


@register_model('fla')
class FlashLinearAttentionLMWrapper(HFLM):
    def __init__(self, **kwargs) -> FlashLinearAttentionLMWrapper:

        # TODO: provide options for doing inference with different kernels

        super().__init__(**kwargs)
    
    def _create_model(self, pretrained, **kwargs):
        # Remove lm-eval specific kwargs that transformers doesn't recognize
        # These are framework-specific parameters that shouldn't reach from_pretrained
        lm_eval_only_params = ['dtype', 'parallelize', 'gpus']
        for param in lm_eval_only_params:
            kwargs.pop(param, None)
        
        # Load the model - it will use torch_dtype from config.json
        # device_map and other transformers params are preserved
        self._model = AutoModelForCausalLM.from_pretrained(
            pretrained,
            **kwargs
        )
        
        return self._model


if __name__ == "__main__":
    cli_evaluate()
