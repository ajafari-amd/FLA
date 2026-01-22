#!/usr/bin/env python3
"""
Simple test script for HyDRA2 model.
"""

import torch
from fla.models.hydra2 import Hydra2Config, Hydra2ForCausalLM, Hydra2Model


def test_hydra2_config():
    """Test configuration creation."""
    print("Testing Hydra2Config...")
    config = Hydra2Config(
        hidden_size=512,
        num_heads=4,
        head_dim=128,
        num_hidden_layers=4,
        vocab_size=1000,
        cayley_rank=2,
    )
    assert config.hidden_size == 512
    assert config.num_heads == 4
    assert config.head_dim == 128
    print("✓ Hydra2Config test passed")


def test_hydra2_model():
    """Test model creation and forward pass."""
    print("\nTesting Hydra2Model...")
    config = Hydra2Config(
        hidden_size=256,
        num_heads=2,
        head_dim=96,  # 2 * 96 = 192 = 0.75 * 256
        num_hidden_layers=2,
        vocab_size=1000,
        cayley_rank=2,
        attn_mode='token',  # Use token mode for simplicity
    )
    
    model = Hydra2Model(config)
    
    # Test forward pass
    batch_size = 2
    seq_len = 8
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    print(f"✓ Forward pass output shape: {outputs.last_hidden_state.shape}")
    print("✓ Hydra2Model test passed")


def test_hydra2_for_causal_lm():
    """Test causal LM model."""
    print("\nTesting Hydra2ForCausalLM...")
    config = Hydra2Config(
        hidden_size=256,
        num_heads=2,
        head_dim=96,
        num_hidden_layers=2,
        vocab_size=1000,
        cayley_rank=2,
        attn_mode='token',
    )
    
    model = Hydra2ForCausalLM(config)
    
    # Test forward pass without labels
    batch_size = 2
    seq_len = 8
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    outputs = model(input_ids)
    assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
    print(f"✓ Logits shape: {outputs.logits.shape}")
    
    # Test forward pass with labels
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    outputs = model(input_ids, labels=labels)
    assert outputs.loss is not None
    print(f"✓ Loss computed: {outputs.loss.item():.4f}")
    print("✓ Hydra2ForCausalLM test passed")


def test_multihead():
    """Test multi-head functionality."""
    print("\nTesting multi-head support...")
    config = Hydra2Config(
        hidden_size=512,
        num_heads=4,
        head_dim=96,  # 4 * 96 = 384 = 0.75 * 512
        num_v_heads=4,
        num_hidden_layers=2,
        vocab_size=1000,
        cayley_rank=2,
        attn_mode='token',
    )
    
    model = Hydra2ForCausalLM(config)
    
    batch_size = 2
    seq_len = 8
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    outputs = model(input_ids)
    assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
    print(f"✓ Multi-head output shape: {outputs.logits.shape}")
    print("✓ Multi-head test passed")


def test_with_cache():
    """Test caching for autoregressive generation."""
    print("\nTesting with cache...")
    config = Hydra2Config(
        hidden_size=256,
        num_heads=2,
        head_dim=96,
        num_hidden_layers=2,
        vocab_size=1000,
        cayley_rank=2,
        attn_mode='token',
        use_cache=True,
    )
    
    model = Hydra2ForCausalLM(config)
    model.eval()
    
    batch_size = 1
    seq_len = 4
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    # First forward pass
    with torch.no_grad():
        outputs1 = model(input_ids, use_cache=True)
        past_key_values = outputs1.past_key_values
    
    # Second forward pass with cache
    next_token = torch.randint(0, config.vocab_size, (batch_size, 1))
    with torch.no_grad():
        outputs2 = model(next_token, past_key_values=past_key_values, use_cache=True)
    
    print(f"✓ Cached forward pass successful")
    print("✓ Cache test passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Running HyDRA2 Tests")
    print("=" * 60)
    
    try:
        test_hydra2_config()
        test_hydra2_model()
        test_hydra2_for_causal_lm()
        test_multihead()
        test_with_cache()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

