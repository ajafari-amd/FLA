#!/usr/bin/env python3
"""Quick import test for HyDRA2 - run from fla directory"""

import sys
import os

# Add the parent directory to the path so we can import fla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing HyDRA2 imports...")
try:
    import torch
    from fla.models.hydra2 import Hydra2Config, Hydra2ForCausalLM, Hydra2Model
    print("✓ Import successful")
    
    # Check if CUDA is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Use non-fused operations if on CPU
    use_fused = torch.cuda.is_available()
    
    print("\nCreating config...")
    config = Hydra2Config(
        hidden_size=256,
        num_heads=2,
        head_dim=96,
        num_hidden_layers=2,
        vocab_size=1000,
        cayley_rank=2,
        fuse_norm=use_fused,  # Only use fused norm on GPU
        fuse_swiglu=use_fused,  # Only use fused swiglu on GPU
    )
    print("✓ Config created")
    print(f"  - fuse_norm: {config.fuse_norm}")
    print(f"  - fuse_swiglu: {config.fuse_swiglu}")
    
    print("\nCreating model...")
    model = Hydra2ForCausalLM(config).to(device)
    print("✓ Model created")
    
    print("\nTesting forward pass...")
    batch_size = 2
    seq_len = 8
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
    
    outputs = model(input_ids)
    print(f"✓ Forward pass successful, output shape: {outputs.logits.shape}")
    
    print("\nTesting with labels (loss computation)...")
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
    outputs = model(input_ids, labels=labels)
    print(f"✓ Loss computation successful: {outputs.loss.item():.4f}")
    
    print("\nTesting with use_cache...")
    model.eval()
    with torch.no_grad():
        outputs1 = model(input_ids[:, :4], use_cache=True)
        past_key_values = outputs1.past_key_values
        outputs2 = model(input_ids[:, 4:5], past_key_values=past_key_values, use_cache=True)
    print(f"✓ Caching works correctly")
    
    print("\n" + "="*50)
    print("All tests passed successfully!")
    print("="*50)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
