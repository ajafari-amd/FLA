#!/usr/bin/env python3
"""Check parameter count for original HyDRA model."""

import sys
import os

# Add the fla directory to path
fla_dir = './'
if fla_dir not in sys.path:
    sys.path.insert(0, fla_dir)

# Change to fla directory for imports
os.chdir(fla_dir)

from fla.models.hydra import HydraConfig, HydraForCausalLM

def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_config(config_path, name):
    """Load a config and report parameter count."""
    print(f"\n{'='*60}")
    print(f"Configuration: {name}")
    print(f"{'='*60}")
    
    try:
        config = HydraConfig.from_json_file(config_path)
        print(f"Config details:")
        print(f"  - hidden_size: {config.hidden_size}")
        print(f"  - state_row_dim: {config.state_row_dim}")
        print(f"  - state_col_dim: {config.state_col_dim}")
        print(f"  - cayley_rank: {config.cayley_rank}")
        print(f"  - hydra_chunk_size: {config.hydra_chunk_size}")
        print(f"  - num_hidden_layers: {config.num_hidden_layers}")
        print(f"  - attn_mode: {config.attn_mode}")
        
        model = HydraForCausalLM(config)
        num_params = count_parameters(model)
        print(f"\nTrainable parameters: {num_params:,} (~{num_params/1e6:.1f}M)")
    except Exception as e:
        print(f"Error loading config or model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    configs_dir = "./legacy/training/configs"
    
    check_config(f"{configs_dir}/hydra_340M.json", "Original HyDRA 340M Config")

