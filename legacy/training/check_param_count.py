#!/usr/bin/env python3
"""Quick script to check parameter counts for different HyDRA2 configurations."""

import sys
import os

# Add the fla directory to path
fla_dir = './'
if fla_dir not in sys.path:
    sys.path.insert(0, fla_dir)

# Change to fla directory for imports
os.chdir(fla_dir)

from fla.models.hydra2 import Hydra2Config, Hydra2ForCausalLM
import torch

def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_config(config_path, name):
    """Load a config and report parameter count."""
    print(f"\n{'='*60}")
    print(f"Configuration: {name}")
    print(f"{'='*60}")
    
    try:
        config = Hydra2Config.from_json_file(config_path)
        print(f"Config details:")
        print(f"  - hidden_size: {config.hidden_size}")
        print(f"  - num_heads: {config.num_heads}")
        print(f"  - num_hidden_layers: {config.num_hidden_layers}")
        print(f"  - cayley_rank: {config.cayley_rank}")
        print(f"  - expand_v: {config.expand_v}")
        print(f"  - hidden_ratio: {config.hidden_ratio}")
        
        # Create model (without initializing weights for speed)
        model = Hydra2ForCausalLM(config)
        params = count_parameters(model)
        
        print(f"\nTotal parameters: {params:,} ({params/1e6:.1f}M)")
        print(f"Target: 340M")
        print(f"Ratio: {params/340e6:.2f}x")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    configs_dir = "./legacy/training/configs"
    
    check_config(f"{configs_dir}/hydra2_340M.json", "Original 340M Config")
    check_config(f"{configs_dir}/hydra2_340M_v2.json", "New 340M Config (v2)")
    check_config(f"{configs_dir}/hydra2_340M_true.json", "True 340M Config (v3)")

