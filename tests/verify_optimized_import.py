"""
Verification script to check that the Rotary GLA model uses the optimized implementation.
"""

import os
import sys

# Add the parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
fla_root = os.path.abspath(os.path.join(current_dir, '..'))
if fla_root not in sys.path:
    sys.path.insert(0, fla_root)

print("="*80)
print("VERIFYING OPTIMIZED GLA IMPLEMENTATION")
print("="*80)
print()

# Check what the rotary_gla layer imports
print("Step 1: Checking rotary_gla.py imports...")
print("-" * 80)

from fla.layers import rotary_gla
import inspect

# Get the source file of the module
source_file = inspect.getsourcefile(rotary_gla)
print(f"✓ rotary_gla module location: {source_file}")
print()

# Read the import statement from the file
with open(source_file, 'r') as f:
    lines = f.readlines()
    for i, line in enumerate(lines, 1):
        if 'from fla.ops.gla' in line and 'import' in line:
            print(f"Line {i}: {line.strip()}")

print()
print("Step 2: Checking what function is actually imported...")
print("-" * 80)

# Check if the optimized version is imported
try:
    from fla.layers.rotary_gla import RotaryGatedLinearAttention
    print("✓ RotaryGatedLinearAttention imported successfully")
    
    # Check the forward method to see what function it uses
    source_code = inspect.getsource(RotaryGatedLinearAttention.forward)
    
    if 'chunk_gla_pytorch_optimized' in source_code:
        print("✓ CONFIRMED: Uses chunk_gla_pytorch_optimized")
        print("  ✅ The model will use the OPTIMIZED implementation!")
    elif 'chunk_gla_pytorch' in source_code:
        print("⚠ WARNING: Uses chunk_gla_pytorch (naive version)")
        print("  ❌ The model is using the NAIVE implementation")
    else:
        print("? Unable to determine which implementation is used")
        print("  Searching for 'chunk_gla' calls in forward method:")
        for line in source_code.split('\n'):
            if 'chunk_gla' in line.lower():
                print(f"  Found: {line.strip()}")
    
    print()
    
except Exception as e:
    print(f"✗ Error during import: {e}")
    import traceback
    traceback.print_exc()

print()
print("Step 3: Testing instantiation...")
print("-" * 80)

try:
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    layer = RotaryGatedLinearAttention(
        mode='chunk',
        hidden_size=256,
        expand_k=0.5,
        expand_v=1.0,
        num_heads=4,
        use_short_conv=False,
        use_output_gate=True,
        gate_fn='swish',
        layer_idx=0,
    ).to(device)
    
    print(f"✓ Layer instantiated successfully on {device}")
    
    # Test a small forward pass
    test_input = torch.randn(1, 32, 256, device=device)
    with torch.no_grad():
        output, _, _ = layer(test_input, use_cache=False)
    
    print(f"✓ Forward pass successful, output shape: {output.shape}")
    print()
    
except Exception as e:
    print(f"✗ Error during testing: {e}")
    import traceback
    traceback.print_exc()
    print()

print("="*80)
print("VERIFICATION COMPLETE")
print("="*80)
print()
print("Summary:")
print("  If you see '✅ The model will use the OPTIMIZED implementation!' above,")
print("  then your training script will use the optimized PyTorch implementation.")
print("="*80)

