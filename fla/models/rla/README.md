# Rotation Linear Attention (RLA)

## Overview

**Rotation Linear Attention (RLA)** is a principled modification of Gated Linear Attention (GLA) that replaces decay-based forgetting with pure phase rotations. Instead of attenuating past information through multiplicative gates, RLA preserves the magnitude of the memory state while allowing it to evolve through input-dependent phase rotations.

## Key Differences from GLA

| Feature | GLA (Gated Linear Attention) | RLA (Rotation Linear Attention) |
|---------|------------------------------|----------------------------------|
| **State Evolution** | `S_t = Diag(α_t) S_{t-1} + k_t⊤ v_t` | `S_t = Diag(e^{iθ_t}) S_{t-1} + k_t⊤ v_t` |
| **Gate Type** | Decay gates `α_t ∈ (0,1)^{d_k}` | Rotation operators `e^{iθ_t}, θ_t ∈ ℝ^{d_k}` |
| **State Type** | Real-valued | Complex-valued |
| **Memory Dynamics** | Exponential decay (forgetting) | Oscillatory (information preserved) |
| **Magnitude** | Decays over time | Preserved (unit magnitude rotations) |
| **Output** | Real | Complex → projected to real via [Re(o), Im(o)] |

## Mathematical Formulation

### Recurrence

For each timestep `t` and head `h`:

```
S_t^{(h)} = Diag(exp(iθ_t^{(h)})) S_{t-1}^{(h)} + k_t^{(h)⊤} v_t^{(h)}
o_t^{(h)} = q_t^{(h)} S_t^{(h)}
```

Where:
- `θ_t ∈ ℝ^{d_k}` are input-dependent phase angles (in radians)
- `S_t ∈ ℂ^{d_k × d_v}` is the complex-valued hidden state
- `o_t ∈ ℂ^{d_v}` is the complex output

### Phase Parameterization

```python
θ_t = ω · LayerNorm(x_t W_θ)
```

Where:
- `W_θ` is a trainable projection matrix (low-rank bottleneck)
- `ω` is a learnable scalar gain (initialized to 0.1)
- `LayerNorm` is applied over the key dimension for stability

### Real-Valued Output

The complex output is converted to real space by concatenating real and imaginary parts:

```python
y_t = [Re(o_t), Im(o_t)] @ W^O
```

Where `W^O ∈ ℝ^{2d_v × d}` projects the concatenated vector back to the model's hidden dimension.

## Implementation Details

### Chunk-Wise Parallelization

RLA uses the same chunk-wise parallel computation strategy as GLA:

1. **Phase Accumulation**: Rotation phases compose additively

   ```
   ∏_{j=a}^b exp(iθ_j) = exp(i ∑_{j=a}^b θ_j)
   ```

2. **Within-Chunk**: Parallel computation using cumulative phase sums
3. **Across-Chunks**: Sequential state propagation with accumulated rotations

### Complex Number Implementation

- Uses PyTorch's native complex number support (`torch.cfloat`)
- Hidden states stored as `S_t = A_t + iB_t` where `A_t, B_t ∈ ℝ^{d_k × d_v}`
- Rotations applied via complex multiplication

### Memory and Efficiency

- **Memory**: 2× that of GLA (complex vs. real states)
- **Computation**: Similar to GLA with additional complex arithmetic
- **Parallelization**: Identical structure to GLA's chunk-wise approach

## Model Configuration

```json
{
  "model_type": "rla",
  "hidden_size": 1024,
  "num_hidden_layers": 24,
  "num_heads": 4,
  "expand_k": 0.5,
  "expand_v": 1.0,
  "phase_normalizer": 1.0,
  "phase_scale_init": 0.1,
  "attn_mode": "chunk",
  "use_short_conv": false,
  "use_output_gate": true,
  "hidden_act": "swish",
  "fuse_norm": true,
  "vocab_size": 32000
}
```

### Key Parameters

- **`phase_normalizer`**: Normalizer for phase angles after LayerNorm (default: 1.0)
- **`phase_scale_init`**: Initial value for learnable phase scale ω (default: 0.1)
- Other parameters follow GLA conventions

## Usage

### Training

```bash
# Basic training
bash train_rla.sh \
  type=rla \
  model=configs/rla_340M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  gpus=8

# Or use the convenience script
bash rla_run.sh
```

### Inference

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("path/to/rla/checkpoint")
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

# Generate
inputs = tokenizer("Hello, I am", return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0]))
```

### Direct Layer Usage

```python
from fla.layers.rotation_linear_attention import RotationLinearAttention

# Create RLA layer
rla_layer = RotationLinearAttention(
    hidden_size=1024,
    num_heads=4,
    expand_k=0.5,
    expand_v=1.0,
    phase_scale_init=0.1,
)

# Forward pass
hidden_states = torch.randn(2, 128, 1024)  # [batch, seq_len, hidden_size]
output, _, _ = rla_layer(hidden_states)
# output shape: [2, 128, 1024]
```

## Advantages

1. **Information Preservation**: Unit-magnitude rotations preserve information without decay
2. **Oscillatory Dynamics**: Enables modeling of periodic patterns in data
3. **Theoretical Elegance**: Pure rotation is a natural alternative to decay
4. **Efficient Training**: Same chunk-wise parallelization as GLA

## Limitations

1. **Memory**: 2× memory usage vs. GLA due to complex-valued states
2. **Complexity**: Additional computational overhead from complex arithmetic
3. **Novelty**: Less explored than decay-based mechanisms

## File Structure

```
fla/
├── ops/rla/
│   ├── __init__.py
│   └── chunk_pytorch_optimized.py    # Core RLA ops
├── layers/
│   └── rotation_linear_attention.py  # RLA layer
└── models/rla/
    ├── __init__.py
    ├── configuration_rla.py           # Model configuration
    ├── modeling_rla.py                # Full model implementation
    └── README.md                      # This file

legacy/training/
├── configs/
│   └── rla_340M.json                  # 340M parameter config
├── train_rla.sh                       # Training script
└── rla_run.sh                         # Convenience wrapper
```

## Citation

If you use RLA in your research, please cite:

```bibtex
@article{rla2026,
  title={Rotation Linear Attention: Replacing Decay with Phase Rotations},
  author={Your Name},
  journal={arXiv preprint},
  year={2026}
}
```

## References

- **GLA Paper**: [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635)
- **FLA Library**: [Flash Linear Attention](https://github.com/sustcsonglin/flash-linear-attention)

## Contact

For questions or issues, please open an issue on the GitHub repository.

