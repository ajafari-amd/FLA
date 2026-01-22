# -*- coding: utf-8 -*-
# Copyright (c) 2024-2026

import warnings

from transformers.configuration_utils import PretrainedConfig


class RLAConfig(PretrainedConfig):
    """
    Configuration class for Rotation Linear Attention (RLA) models.

    RLA is a variant of linear attention that replaces decay-based forgetting
    with pure phase rotations, preserving information magnitude while enabling
    oscillatory memory dynamics.

    Args:
        hidden_size (int, optional):
            Dimensionality of the encoder layers and the pooler layer. Defaults to 2048.
        expand_k (float, optional):
            Expansion ratio for the key dimension. Defaults to 0.5.
        expand_v (float, optional):
            Expansion ratio for the value dimension. Defaults to 1.0.
        hidden_ratio (int, optional):
            Ratio for the hidden size of the feedforward layer. Defaults to 4.
        intermediate_size (int, optional):
            Dimensionality of the "intermediate" (i.e., feedforward) layer in the Transformer encoder.
            If None, it will be set to hidden_size * hidden_ratio. Defaults to None.
        num_hidden_layers (int, optional):
            Number of hidden layers in the Transformer encoder. Defaults to 24.
        num_heads (int, optional):
            Number of attention heads for each attention layer. Defaults to 4.
        num_kv_heads (int, optional):
            Number of key-value heads for grouped-query attention. If None, same as num_heads. Defaults to None.
        feature_map (str, optional):
            Feature map function applied to queries/keys. Defaults to None.
        attn_mode (str, optional):
            Attention computation mode. Defaults to "chunk".
        use_short_conv (bool, optional):
            Whether to use short convolutions. Defaults to False.
        conv_size (int, optional):
            Kernel size for short convolutions (if used). Defaults to 4.
        use_output_gate (bool, optional):
            Whether to use output gating. Defaults to True.
        clamp_min (float, optional):
            Minimum value for clamping (if used). Defaults to None.
        hidden_act (str, optional):
            The non-linear activation function (function or string). Defaults to "swish".
        max_position_embeddings (int, optional):
            The maximum sequence length that this model might ever be used with. Defaults to 2048.
        elementwise_affine (bool, optional):
            Whether to use learnable parameters in normalization layers. Defaults to True.
        norm_eps (float, optional):
            The epsilon used by the normalization layers. Defaults to 1e-6.
        phase_normalizer (float, optional):
            Normalizer for phase angles after LayerNorm. Defaults to 1.0.
        phase_scale_init (float, optional):
            Initial value for the learnable phase scale ω. Defaults to 0.1.
        attn (dict, optional):
            Configuration for hybrid attention layers. Defaults to None.
        use_cache (bool, optional):
            Whether or not the model should return the last key/values attentions. Defaults to True.
        pad_token_id (int, optional):
            The id of the padding token. Defaults to None.
        bos_token_id (int, optional):
            The id of the "beginning-of-sequence" token. Defaults to 1.
        eos_token_id (int, optional):
            The id of the "end-of-sequence" token. Defaults to 2.
        tie_word_embeddings (bool, optional):
            Whether to tie the weights of the input embeddings and the output embeddings. Defaults to False.
        initializer_range (float, optional):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
            Defaults to 0.02.
        fuse_norm (bool, optional):
            Whether to fuse normalization operations for efficiency. Defaults to True.
        fuse_swiglu (bool, optional):
            Whether to fuse SwiGLU operations. Defaults to True.
        fuse_cross_entropy (bool, optional):
            Whether to fuse cross-entropy computation. Defaults to True.
        fuse_linear_cross_entropy (bool, optional):
            Whether to fuse linear and cross-entropy computation. Defaults to False.
        use_l2warp (bool, optional):
            Whether to use L2 warping. Defaults to False.
        vocab_size (int, optional):
            Vocabulary size of the RLA model. Defaults to 32000.
        gradient_accumulation_steps (int, optional):
            Number of gradient accumulation steps for loss averaging. Defaults to 1.
    """

    model_type = 'rla'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_k: float = 0.5,
        expand_v: float = 1.,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        num_hidden_layers: int = 24,
        num_heads: int = 4,
        num_kv_heads: int | None = None,
        feature_map: str | None = None,
        attn_mode: str = "chunk",
        use_short_conv: bool = False,
        conv_size: int = 4,
        use_output_gate: bool = True,
        clamp_min: float | None = None,
        hidden_act: str = "swish",
        max_position_embeddings: int = 2048,
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-6,
        phase_normalizer: float = 1.0,
        phase_scale_init: float = 0.1,
        attn: dict | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        vocab_size: int = 32000,
        gradient_accumulation_steps: int = 1,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.feature_map = feature_map
        self.attn_mode = attn_mode
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.use_output_gate = use_output_gate
        self.clamp_min = clamp_min
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.elementwise_affine = elementwise_affine
        self.norm_eps = norm_eps
        self.phase_normalizer = phase_normalizer
        self.phase_scale_init = phase_scale_init
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range

        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size
        self.gradient_accumulation_steps = gradient_accumulation_steps

        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError(
                "`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot be True at the same time.",
            )
        if fuse_linear_cross_entropy:
            warnings.warn(
                "`fuse_linear_cross_entropy` is enabled, which can improve memory efficiency "
                "at the potential cost of reduced precision. "
                "If you observe issues like loss divergence, consider disabling this setting.",
            )

        if attn is not None:
            if not isinstance(attn, dict):
                raise ValueError("attn must be a dictionary")
            if 'layers' not in attn:
                raise ValueError("Layer indices must be provided to initialize hybrid attention layers")
            if 'num_heads' not in attn:
                raise ValueError("Number of heads must be provided to initialize hybrid attention layers")
            attn['num_kv_heads'] = attn.get('num_kv_heads', attn['num_heads'])
            attn['qkv_bias'] = attn.get('qkv_bias', False)
            attn['window_size'] = attn.get('window_size', None)
            attn['rope_theta'] = attn.get('rope_theta', 10000.)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

