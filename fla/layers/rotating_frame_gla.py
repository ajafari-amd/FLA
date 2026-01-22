# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Rotating Frame GLA: Complex-valued GLA using rotating frame decomposition
# This implementation uses 4x real GLA kernel calls to achieve complex-valued attention
# without modifying the underlying Triton kernels.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from fla.layers.utils import get_unpad_data, index_first_axis, pad_input
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.activations import ACT2FN
from fla.ops.gla import chunk_gla, fused_chunk_gla, fused_recurrent_gla

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


class RotatingFrameGLA(nn.Module):
    r"""
    Rotating Frame GLA: Complex-valued extension of Gated Linear Attention.
    
    This implements the "rotating frame" trick that removes complex multipliers from
    the state update and pushes them into rotated keys/queries. This allows reusing
    the same real GLA kernel to build complex-valued attention.
    
    Key idea:
    - Define cumulative phase: ψ_t = ψ_{t-1} + θ_t, ψ_0 = 0
    - Transform to rotating frame: S̃_t = Diag(e^{-iψ_t}) S_t
    - This gives: S̃_t = Diag(α_t) S̃_{t-1} + k̃_t v_t^T
    - Where k̃_t = e^{-iψ_t} ⊙ k_t = (cos(ψ_t) - i*sin(ψ_t)) ⊙ k_t
    
    For real k_t, we get:
    - k^(c) = cos(ψ_t) ⊙ k_t  (real part of rotated key)
    - k^(s) = -sin(ψ_t) ⊙ k_t (imaginary part of rotated key)
    
    Output is computed with 4 GLA calls:
    - A = GLA(q^(c), k^(c), v, α) → (q^(c))^T S̃^Re
    - B = GLA(q^(s), k^(s), v, α) → (q^(s))^T S̃^Im  
    - C = GLA(q^(c), k^(s), v, α) → (q^(c))^T S̃^Im
    - D = GLA(q^(s), k^(c), v, α) → (q^(s))^T S̃^Re
    
    Then: ℜ(o_t) = A - B, ℑ(o_t) = C + D
    
    Args:
        mode (str, Optional):
            Which GLA kernel to use. Default: `chunk`.
        hidden_size (int, Optional):
            The hidden size of the input. Default: 1024.
        expand_k (float, Optional):
            The expansion ratio for the key dim. Default: 0.5.
        expand_v (float, Optional):
            The expansion ratio for the value dim. Default: 1.0.
        num_heads (int, Optional):
            The number of heads. Default: 4.
        num_kv_heads (int, Optional):
            The number of key/value heads, used for MQA. Default: None.
        feature_map (str, Optional):
            Feature map function applied to queries/keys. Default: None.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `False`.
        conv_size (int, Optional):
            The kernel size of the short convolution. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution. Default: `False`.
        use_output_gate (bool, Optional):
            Whether to use output gate. Default: `True`.
        gate_fn (str, Optional):
            The activation function for the output gate. Default: `swish`.
        elementwise_affine (bool, Optional):
            If `True`, applies elementwise affine to LayerNorm. Default: `True`.
        norm_eps (float, Optional):
            The epsilon value for the layernorm/rmsnorm layer. Default: 1e-5.
        gate_logit_normalizer (int, Optional):
            The normalizer for the gate logits. Default: 16.
        gate_low_rank_dim (int, Optional):
            The low rank dim for the gate projection. Default: 16.
        clamp_min (float, Optional):
            The minimum value for the gate logits. Default: None.
        fuse_norm (bool, Optional):
            Whether to fuse the norm and output gate. Default: `True`.
        output_mode (str, Optional):
            How to combine real/imag outputs. Options: 'real', 'imag', 'concat', 'magnitude'.
            Default: 'real'.
        layer_idx (int, Optional):
            The index of the layer. Default: None.
    """

    def __init__(
        self,
        mode: str = 'chunk',
        hidden_size: int = 1024,
        expand_k: float = 0.5,
        expand_v: float = 1.0,
        num_heads: int = 4,
        num_kv_heads: int | None = None,
        feature_map: str | None = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        use_output_gate: bool = True,
        gate_fn: str = 'swish',
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        gate_low_rank_dim: int = 16,
        clamp_min: float | None = None,
        fuse_norm: bool = True,
        output_mode: str = 'real',
        layer_idx: int = None,
    ) -> RotatingFrameGLA:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.feature_map_fn = ACT2FN[feature_map] if feature_map is not None else None

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.use_output_gate = use_output_gate
        self.output_mode = output_mode

        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.key_dim_per_group = self.key_dim // self.num_kv_groups
        self.value_dim_per_group = self.value_dim // self.num_kv_groups
        self.clamp_min = clamp_min
        self.layer_idx = layer_idx
        self.avg_psi = 0.0  # Initialize for tracking average psi (cumulative phase) value

        assert mode in ['chunk', 'fused_recurrent', 'fused_chunk'], f"Not supported mode `{mode}`."
        assert self.key_dim % num_heads == 0, f"key dim must be divisible by num_heads of {num_heads}"
        assert self.value_dim % num_heads == 0, f"value dim must be divisible by num_heads of {num_heads}"
        assert output_mode in ['real', 'imag', 'concat', 'magnitude', 'phase'], f"Not supported output_mode `{output_mode}`."

        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim_per_group, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim_per_group, bias=False)
        if self.use_output_gate:
            # For concat mode, we need 2x the value_dim for the gate
            gate_dim = self.value_dim * 2 if output_mode == 'concat' else self.value_dim
            self.g_proj = nn.Linear(hidden_size, gate_dim, bias=False)

        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim_per_group,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim_per_group,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )

        # Forget gate projection (alpha/decay)
        self.gk_proj = nn.Sequential(
            nn.Linear(hidden_size, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, self.key_dim_per_group, bias=True)
        )
        
        # Phase projection for rotating frame (theta)
        # This learns the per-step phase increment θ_t
        self.theta_proj = nn.Sequential(
            nn.Linear(hidden_size, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, self.key_dim_per_group, bias=True)
        )
        
        # Output projection dimension depends on output_mode
        out_proj_dim = self.value_dim * 2 if output_mode == 'concat' else self.value_dim
        self.o_proj = nn.Linear(out_proj_dim, hidden_size, bias=False)

        # Determine head_v_dim for norm based on output_mode
        norm_head_dim = self.head_v_dim * 2 if output_mode == 'concat' else self.head_v_dim

        if gate_fn == 'swish' and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size=norm_head_dim,
                elementwise_affine=elementwise_affine,
                eps=norm_eps,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size=norm_head_dim,
                elementwise_affine=elementwise_affine,
                eps=norm_eps,
                dtype=torch.float32
            )
            self.gate_fn = ACT2FN[gate_fn]

        self.gate_logit_normalizer = gate_logit_normalizer

    def _run_gla_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gk: torch.Tensor,
        mode: str,
        recurrent_state: torch.Tensor | None,
        use_cache: bool,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the appropriate GLA kernel based on mode."""
        if mode == 'fused_recurrent':
            o, recurrent_state = fused_recurrent_gla(
                q=q,
                k=k,
                v=v,
                gk=gk,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        elif mode == 'fused_chunk':
            o, recurrent_state = fused_chunk_gla(
                q=q,
                k=k,
                v=v,
                g=gk,
                initial_state=recurrent_state,
                output_final_state=use_cache,
            )
        elif mode == 'chunk':
            o, recurrent_state = chunk_gla(
                q=q,
                k=k,
                v=v,
                g=gk,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")
        return o, recurrent_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        mode = 'fused_recurrent' if hidden_states.shape[1] <= 64 else self.mode

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]

        cu_seqlens = kwargs.get('cu_seqlens')
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
        
        # Compute forget gate (alpha/decay)
        gk = self.gk_proj(hidden_states)
        
        # Compute phase increment (theta)
        theta = self.theta_proj(hidden_states).float()

        q = rearrange(q, '... (h d) -> ... h d', d=self.head_k_dim)
        if self.num_kv_groups > 1:
            k, gk, theta = (repeat(x, '... (h d) -> ... (h g) d', g=self.num_kv_groups, d=self.head_k_dim) for x in (k, gk, theta))
            v = repeat(v, '... (h d) -> ... (h g) d', g=self.num_kv_groups, d=self.head_v_dim)
        else:
            k, gk, theta = (rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim) for x in (k, gk, theta))
            v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        if self.clamp_min is not None:
            gk = torch.clamp_min(gk, self.clamp_min)

        if self.feature_map_fn is not None:
            q, k = map(self.feature_map_fn, (q, k))

        # Compute cumulative phase: ψ_t = Σ_{i=1}^{t} θ_i
        # theta shape: [B, T, H, K] -> cumsum along T dimension
        psi = torch.cumsum(theta, dim=1)  # [B, T, H, K]
        psi = (psi + torch.pi) % (2 * torch.pi) - torch.pi


        # Store average psi value for logging (detach to avoid memory issues)
        if self.training:
            self.avg_psi = psi.detach().mean().item()
        
        # Compute cos and sin of cumulative phase (keep same dtype as q/k)
        cos_psi = torch.cos(psi).to(q.dtype)  # [B, T, H, K]
        sin_psi = torch.sin(psi).to(q.dtype)  # [B, T, H, K]

    
        
        # Rotate keys: k^(c) = cos(ψ) ⊙ k, k^(s) = -sin(ψ) ⊙ k
        k_cos = cos_psi * k  # [B, T, H, K]
        k_sin = -sin_psi * k  # [B, T, H, K] (note the negative sign)
        
        # Rotate queries: q^(c) = cos(ψ) ⊙ q, q^(s) = sin(ψ) ⊙ q
        q_cos = cos_psi * q  # [B, T, H, K]
        q_sin = sin_psi * q  # [B, T, H, K]

        # Get recurrent states for real and imaginary parts
        recurrent_state_re = None
        recurrent_state_im = None
        if last_state is not None:
            recurrent_state_re = last_state.get('recurrent_state_re')
            recurrent_state_im = last_state.get('recurrent_state_im')

        # Run 4 GLA kernel calls
        # A = GLA(q^(c), k^(c), v, α) = (q^(c))^T S̃^Re
        o_A, state_re_A = self._run_gla_kernel(
            q_cos, k_cos, v, gk, mode, recurrent_state_re, use_cache, cu_seqlens
        )
        
        # B = GLA(q^(s), k^(s), v, α) = (q^(s))^T S̃^Im
        o_B, state_im_B = self._run_gla_kernel(
            q_sin, k_sin, v, gk, mode, recurrent_state_im, use_cache, cu_seqlens
        )
        
        # C = GLA(q^(c), k^(s), v, α) = (q^(c))^T S̃^Im
        o_C, _ = self._run_gla_kernel(
            q_cos, k_sin, v, gk, mode, recurrent_state_im, use_cache, cu_seqlens
        )
        
        # D = GLA(q^(s), k^(c), v, α) = (q^(s))^T S̃^Re
        o_D, _ = self._run_gla_kernel(
            q_sin, k_cos, v, gk, mode, recurrent_state_re, use_cache, cu_seqlens
        )
        
        # Combine outputs: ℜ(o) = A - B, ℑ(o) = C + D
        # Note: torch.complex() doesn't support bfloat16, so we compute directly
        o_real = o_A - o_B  # [B, T, H, V]
        o_imag = o_C + o_D  # [B, T, H, V]
        
        # Extract output based on output_mode
        if self.output_mode == 'real':
            o = o_real
        elif self.output_mode == 'imag':
            o = o_imag
        elif self.output_mode == 'concat':
            o = torch.cat([o_real, o_imag], dim=-1)  # [B, T, H, 2*V]
        elif self.output_mode == 'magnitude':
            o = torch.sqrt(o_real.float() ** 2 + o_imag.float() ** 2 + 1e-8).to(o_real.dtype)
        elif self.output_mode == 'phase':
            o = torch.atan2(o_imag.float(), o_real.float()).to(o_real.dtype)
        else:
            raise ValueError(f"Unknown output_mode: {self.output_mode}")

        if past_key_values is not None:
            past_key_values.update(
                recurrent_state_re=state_re_A,
                recurrent_state_im=state_im_B,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                layer_idx=self.layer_idx,
                offset=q_len,
            )

        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                head_dim = self.head_v_dim * 2 if self.output_mode == 'concat' else self.head_v_dim
                g = rearrange(g, '... (h d) -> ... h d', d=head_dim)
                o = self.g_norm_swish_gate(o, g)
                o = rearrange(o, '... h d -> ... (h d)')
            else:
                o = rearrange(self.g_norm(o), '... h d -> ... (h d)')
                o = o * self.gate_fn(g)
        else:
            o = rearrange(self.g_norm(o), '... h d -> ... (h d)')
        
        o = self.o_proj(o)
        if attention_mask is not None:
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        return o, None, past_key_values
