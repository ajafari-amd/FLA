#!/usr/bin/env python3
"""
Check and compare model parameters for different architectures.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import json
import torch
from transformers import AutoConfig, AutoModelForCausalLM

import fla  # noqa


def count_parameters(model):
    """Count trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def analyze_model(config_path, model_name):
    """Analyze model configuration and count parameters."""
    print(f"\n{'='*80}")
    print(f"Model: {model_name}")
    print(f"Config: {config_path}")
    print('='*80)
    
    # Load config
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    
    print("\nConfiguration:")
    for key in sorted(config_dict.keys()):
        if key not in ['_name_or_path', 'transformers_version']:
            print(f"  {key:30s}: {config_dict[key]}")
    
    # Create model
    config = AutoConfig.from_pretrained(config_path)
    model = AutoModelForCausalLM.from_config(config)
    
    # Count parameters
    trainable, total = count_parameters(model)
    
    print(f"\nParameter Count:")
    print(f"  Trainable parameters: {trainable:,} ({trainable/1e6:.2f}M)")
    print(f"  Total parameters:     {total:,} ({total/1e6:.2f}M)")
    
    # Memory estimate
    param_memory = total * 4 / (1024**3)  # 4 bytes per param in fp32
    print(f"\nMemory Estimate (FP32): {param_memory:.2f} GB")
    print(f"Memory Estimate (BF16): {param_memory/2:.2f} GB")
    
    # Architecture-specific info
    if hasattr(config, 'hidden_size'):
        print(f"\nArchitecture Details:")
        print(f"  Hidden size:     {config.hidden_size}")
        print(f"  Num layers:      {config.num_hidden_layers}")
        print(f"  Vocab size:      {config.vocab_size}")
        
        if hasattr(config, 'num_heads'):
            print(f"  Num heads:       {config.num_heads}")
        if hasattr(config, 'head_dim'):
            print(f"  Head dim:        {config.head_dim}")
        if hasattr(config, 'expand_v'):
            print(f"  Expand V:        {config.expand_v}")
        if hasattr(config, 'cayley_rank'):
            print(f"  Cayley rank:     {config.cayley_rank}")
        
        # Calculate params per layer
        if config.num_hidden_layers > 0:
            embedding_params = config.vocab_size * config.hidden_size
            if config.tie_word_embeddings:
                embedding_params = embedding_params  # Same embedding for input and output
            else:
                embedding_params = embedding_params * 2  # Separate input and output embeddings
            
            layer_params = (total - embedding_params) / config.num_hidden_layers
            print(f"\nParameter Distribution:")
            print(f"  Embeddings:      {embedding_params:,} ({embedding_params/1e6:.2f}M)")
            print(f"  Per layer:       {layer_params:,.0f} ({layer_params/1e6:.2f}M)")
    
    return trainable, total


def main():
    configs = [
        ("configs/hydra2_340M.json", "HyDRA2-340M"),
        ("configs/gated_deltanet_340M.json", "GatedDeltaNet-340M"),
        ("configs/delta_net_340M.json", "DeltaNet-340M"),
        ("configs/gla_340M.json", "GLA-340M"),
    ]
    
    results = []
    for config_path, name in configs:
        if os.path.exists(config_path):
            try:
                trainable, total = analyze_model(config_path, name)
                results.append((name, trainable, total))
            except Exception as e:
                print(f"\nError analyzing {name}: {e}")
                import traceback
                traceback.print_exc()
    
    # Summary comparison
    if results:
        print(f"\n{'='*80}")
        print("SUMMARY COMPARISON")
        print('='*80)
        print(f"{'Model':<30} {'Parameters':>20} {'Size (M)':>15}")
        print('-'*80)
        for name, trainable, total in results:
            print(f"{name:<30} {total:>20,} {total/1e6:>15.2f}M")


if __name__ == "__main__":
    main()

