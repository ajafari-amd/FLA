# HyDRA2: Path-Dependent Matrix State Attention

This is a reimplementation of the HyDRA (Hybrid Dynamic Recurrent Attention) architecture with multi-head support and following the GatedDeltaNet implementation structure.

## Overview

HyDRA2 implements the path-dependent operator factorization for sequence models as described in the paper. The key innovation is the update rule:

```
H_i = L_i @ H_{i-1} @ R_i^T + alpha_i * k_i @ v_i^T
```

where:
- `H_i` is the matrix state at position `i`
- `L_i` and `R_i` are token-conditioned Cayley transforms (orthogonal/stable transports)
- `alpha_i` is a write gate
- `k_i` and `v_i` are key and value projections

## Features

- **Multi-head support**: Unlike the original implementation, this version supports multiple attention heads
- **Stable transports**: Uses low-rank Cayley transforms for numerical stability
- **Short convolutions**: Includes optional 1D convolutions for better local context modeling
- **Gated output**: Supports gated linear units for output projection
- **Multiple modes**: Supports `token`, `chunk`, and `fused_recurrent` execution modes

## Architecture Details

### Parameter Allocation

When `use_gate=True`, the model follows GatedDeltaNet's parameter allocation:
- 0.75 * hidden_size * hidden_size for q_proj and k_proj each
- 1.5 * hidden_size * hidden_size for v_proj, g_proj and o_proj each
- Total: ~6 * hidden_size * hidden_size

**Important**: `num_heads * head_dim = 0.75 * hidden_size`

### Key Components

1. **Write-Transport-Read Factorization**
   - Write: Projects input to rank-1 matrix `alpha * k @ v^T`
   - Transport: Applies left (`L`) and right (`R`) Cayley transforms
   - Read: Queries the state with `H @ q`

2. **Cayley Transports**
   - Low-rank skew-symmetric generators
   - Gated interpolation: `(1 - sigma) * I + sigma * Cayley(U, V)`
   - Maintains near-orthogonality for stability

3. **Multi-Head Processing**
   - Independent states per head
   - Optional grouped-query attention via `num_v_heads`

## Usage

### Basic Usage

```python
from fla.models.hydra2 import Hydra2Config, Hydra2ForCausalLM

# Create configuration
config = Hydra2Config(
    hidden_size=2048,
    num_heads=6,
    head_dim=256,
    num_hidden_layers=21,
    vocab_size=32000,
    cayley_rank=4,
    expand_v=2.0,
)

# Create model
model = Hydra2ForCausalLM(config)

# Use for generation
import torch
input_ids = torch.randint(0, config.vocab_size, (1, 128))
outputs = model(input_ids)
```

### With Transformers AutoModel

```python
from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained("path/to/config")
model = AutoModelForCausalLM.from_config(config)
```

### Configuration Parameters

Key hyperparameters:

- `hidden_size`: Model dimension (default: 2048)
- `num_heads`: Number of attention heads (default: 6)
- `head_dim`: Dimension per head (default: 256)
- `cayley_rank`: Rank of Cayley transform (default: 4)
- `expand_v`: Value dimension expansion ratio (default: 2.0)
- `attn_mode`: Execution mode - `'chunk'`, `'fused_recurrent'`, or `'token'` (default: 'chunk')
- `use_short_conv`: Enable short convolutions (default: True)
- `use_gate`: Enable gated output (default: True)

## Differences from Original HyDRA

1. **Multi-head support**: Original was single-head, this supports multiple heads
2. **GDN structure**: Follows GatedDeltaNet's implementation patterns
3. **Proper normalization**: Uses RMSNorm and FusedRMSNormGated
4. **Short convolutions**: Integrated convolution layers for better local modeling
5. **Causal only**: No bidirectional support (as requested)

## Implementation Notes

### Current Limitations

1. The `chunk` and `fused_recurrent` modes currently fall back to sequential processing. For production use, these should be replaced with optimized CUDA kernels.

2. The right-side readout (`s_proj`) is implemented but not fully utilized in the current token-by-token recurrence.

3. For maximum efficiency, consider implementing custom CUDA kernels for the Cayley transport operations.

### Performance Tips

- Use `attn_mode='chunk'` for training (when optimized)
- Use `attn_mode='fused_recurrent'` for short sequence inference
- Set `cayley_rank=4` for good balance between expressiveness and speed
- Enable `use_short_conv=True` for better performance

## Citation

If you use this implementation, please cite the original HyDRA paper:

```bibtex
@article{hydra2025,
  title={Path-Dependent Operator Factorization for Sequence Models},
  author={...},
  year={2025}
}
```

## License

This implementation follows the license of the FLA library.

