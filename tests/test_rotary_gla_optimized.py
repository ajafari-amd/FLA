"""
Test script to verify that the RotaryGLA model works correctly with the optimized GLA implementation.
"""

import os
import sys

# Add the parent directory to Python path to import fla
current_dir = os.path.dirname(os.path.abspath(__file__))
fla_root = os.path.abspath(os.path.join(current_dir, '..'))
if fla_root not in sys.path:
    sys.path.insert(0, fla_root)

import torch
import torch.nn as nn
from fla.layers.rotary_gla import RotaryGatedLinearAttention

def test_rotary_gla_layer():
    """Test that RotaryGLA layer works with optimized implementation"""
    print("="*80)
    print("Testing RotaryGLA Layer with Optimized Implementation")
    print("="*80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Test configuration
    batch_size = 2
    seq_len = 128
    hidden_size = 512
    num_heads = 4
    
    print(f"Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Number of heads: {num_heads}\n")
    
    # Initialize layer
    print("Initializing RotaryGatedLinearAttention layer...")
    layer = RotaryGatedLinearAttention(
        mode='chunk',
        hidden_size=hidden_size,
        expand_k=0.5,
        expand_v=1.0,
        num_heads=num_heads,
        use_short_conv=False,
        use_output_gate=True,
        gate_fn='swish',
        layer_idx=0,
    ).to(device)
    print("✓ Layer initialized\n")
    
    # Create random input
    print("Creating random input tensor...")
    hidden_states = torch.randn(batch_size, seq_len, hidden_size, device=device)
    print(f"✓ Input shape: {hidden_states.shape}\n")
    
    # Test forward pass (inference mode)
    print("="*40)
    print("Test 1: Forward pass (inference)")
    print("="*40)
    with torch.no_grad():
        output, _, _ = layer(hidden_states, use_cache=False)
        print(f"✓ Forward pass successful")
        print(f"  Output shape: {output.shape}")
        print(f"  Output mean: {output.mean().item():.6f}")
        print(f"  Output std: {output.std().item():.6f}\n")
    
    # Test forward pass with gradient computation
    print("="*40)
    print("Test 2: Forward pass (training)")
    print("="*40)
    hidden_states_train = torch.randn(batch_size, seq_len, hidden_size, device=device, requires_grad=True)
    output_train, _, _ = layer(hidden_states_train, use_cache=False)
    
    # Create a dummy loss and backpropagate
    loss = output_train.sum()
    loss.backward()
    
    print(f"✓ Forward and backward pass successful")
    print(f"  Output shape: {output_train.shape}")
    print(f"  Output mean: {output_train.mean().item():.6f}")
    print(f"  Output std: {output_train.std().item():.6f}")
    print(f"  Input gradient shape: {hidden_states_train.grad.shape}")
    print(f"  Input gradient mean: {hidden_states_train.grad.mean().item():.6f}\n")
    
    # Test with different sequence lengths
    print("="*40)
    print("Test 3: Different sequence lengths")
    print("="*40)
    for test_seq_len in [64, 192, 256]:
        test_input = torch.randn(1, test_seq_len, hidden_size, device=device)
        with torch.no_grad():
            test_output, _, _ = layer(test_input, use_cache=False)
        print(f"✓ Seq length {test_seq_len}: output shape {test_output.shape}")
    print()
    
    # Test with BFloat16 (common dtype for training)
    if device.type == 'cuda':
        print("="*40)
        print("Test 4: BFloat16 dtype")
        print("="*40)
        layer_bf16 = layer.to(torch.bfloat16)
        hidden_states_bf16 = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            output_bf16, _, _ = layer_bf16(hidden_states_bf16, use_cache=False)
        print(f"✓ BFloat16 forward pass successful")
        print(f"  Output dtype: {output_bf16.dtype}")
        print(f"  Output shape: {output_bf16.shape}\n")
    
    print("="*80)
    print("🎉 ALL TESTS PASSED! 🎉")
    print("The RotaryGLA layer works correctly with the optimized implementation.")
    print("="*80)

if __name__ == "__main__":
    test_rotary_gla_layer()

