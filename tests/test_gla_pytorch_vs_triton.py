"""
Test to compare PyTorch implementation of chunk-wise GLA with Triton implementation.
"""

import sys
import os
# Add the project root to Python path to use local fla module
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn.functional as F
from fla.ops.gla import chunk_gla
from fla.ops.gla.chunk_pytorch import chunk_gla_pytorch


def test_chunk_gla_equivalence():
    """
    Test that PyTorch and Triton implementations produce the same results.
    """
    print("=" * 80)
    print("Testing GLA: PyTorch vs Triton Implementation")
    print("=" * 80)
    
    # Test configurations
    configs = [
        # (B, T, H, K, V, chunk_size)
        (2, 128, 4, 64, 64, 64),    # Small test
        (1, 256, 2, 32, 32, 64),    # Different dims
        (2, 192, 4, 64, 64, 64),    # Non-multiple of chunk_size
        (1, 512, 4, 128, 128, 64),  # Larger test
    ]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("WARNING: Triton kernels require CUDA. Skipping Triton tests on CPU.")
        return
    
    all_passed = True
    
    for config_idx, (B, T, H, K, V, chunk_size) in enumerate(configs):
        print(f"\n{'='*80}")
        print(f"Config {config_idx + 1}: B={B}, T={T}, H={H}, K={K}, V={V}, chunk_size={chunk_size}")
        print(f"{'='*80}")
        
        # Generate random inputs
        torch.manual_seed(42 + config_idx)
        q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
        
        # Generate gates in log-space (should be negative)
        g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32))
        
        # Initial state
        h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
        
        scale = K ** -0.5
        
        print(f"\nInput shapes:")
        print(f"  q: {q.shape}, k: {k.shape}, v: {v.shape}, g: {g.shape}")
        print(f"  h0: {h0.shape}")
        print(f"  scale: {scale:.6f}")
        print(f"\nInput statistics:")
        print(f"  q: mean={q.mean():.4f}, std={q.std():.4f}, min={q.min():.4f}, max={q.max():.4f}")
        print(f"  k: mean={k.mean():.4f}, std={k.std():.4f}, min={k.min():.4f}, max={k.max():.4f}")
        print(f"  v: mean={v.mean():.4f}, std={v.std():.4f}, min={v.min():.4f}, max={v.max():.4f}")
        print(f"  g: mean={g.mean():.4f}, std={g.std():.4f}, min={g.min():.4f}, max={g.max():.4f}")
        
        # Run Triton implementation
        print(f"\n{'='*40}")
        print("Running Triton implementation...")
        print(f"{'='*40}")
        try:
            o_triton, ht_triton = chunk_gla(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
            )
            print(f"✓ Triton completed successfully")
            print(f"  o shape: {o_triton.shape}")
            print(f"  ht shape: {ht_triton.shape}")
            print(f"  o: mean={o_triton.mean():.4f}, std={o_triton.std():.4f}, min={o_triton.min():.4f}, max={o_triton.max():.4f}")
            print(f"  ht: mean={ht_triton.mean():.4f}, std={ht_triton.std():.4f}")
        except Exception as e:
            print(f"✗ Triton failed: {e}")
            all_passed = False
            continue
        
        # Run PyTorch implementation
        print(f"\n{'='*40}")
        print("Running PyTorch implementation...")
        print(f"{'='*40}")
        try:
            o_pytorch, ht_pytorch = chunk_gla_pytorch(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
                chunk_size=chunk_size,
            )
            print(f"✓ PyTorch completed successfully")
            print(f"  o shape: {o_pytorch.shape}")
            print(f"  ht shape: {ht_pytorch.shape}")
            print(f"  o: mean={o_pytorch.mean():.4f}, std={o_pytorch.std():.4f}, min={o_pytorch.min():.4f}, max={o_pytorch.max():.4f}")
            print(f"  ht: mean={ht_pytorch.mean():.4f}, std={ht_pytorch.std():.4f}")
        except Exception as e:
            print(f"✗ PyTorch failed: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
            continue
        
        # Compare outputs
        print(f"\n{'='*40}")
        print("Comparing outputs...")
        print(f"{'='*40}")
        
        # Output comparison
        o_diff = (o_triton - o_pytorch).abs()
        o_rel_diff = o_diff / (o_triton.abs() + 1e-8)
        
        print(f"\nOutput (o) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {o_diff.mean():.6e}")
        print(f"    max:  {o_diff.max():.6e}")
        print(f"    std:  {o_diff.std():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {o_rel_diff.mean():.6e}")
        print(f"    max:  {o_rel_diff.max():.6e}")
        
        # Final state comparison
        ht_diff = (ht_triton - ht_pytorch).abs()
        ht_rel_diff = ht_diff / (ht_triton.abs() + 1e-8)
        
        print(f"\nFinal state (ht) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {ht_diff.mean():.6e}")
        print(f"    max:  {ht_diff.max():.6e}")
        print(f"    std:  {ht_diff.std():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {ht_rel_diff.mean():.6e}")
        print(f"    max:  {ht_rel_diff.max():.6e}")
        
        # Check if outputs are close
        # Tolerances account for accumulation differences between Triton and PyTorch
        atol = 2e-2  # Absolute tolerance (0.02)
        rtol = 5e-2  # Relative tolerance (5%)
        
        o_close = torch.allclose(o_triton, o_pytorch, atol=atol, rtol=rtol)
        ht_close = torch.allclose(ht_triton, ht_pytorch, atol=atol, rtol=rtol)
        
        print(f"\n{'='*40}")
        print("Results:")
        print(f"{'='*40}")
        print(f"  Output (o) close? {o_close} (atol={atol}, rtol={rtol})")
        print(f"  Final state (ht) close? {ht_close} (atol={atol}, rtol={rtol})")
        
        if o_close and ht_close:
            print(f"\n✓ Config {config_idx + 1} PASSED")
        else:
            print(f"\n✗ Config {config_idx + 1} FAILED")
            all_passed = False
            
            # Show some sample values for debugging
            print(f"\nSample output values (first 3 elements):")
            print(f"  Triton:  {o_triton[0, 0, 0, :3]}")
            print(f"  PyTorch: {o_pytorch[0, 0, 0, :3]}")
    
    print(f"\n{'='*80}")
    print("Final Summary")
    print(f"{'='*80}")
    if all_passed:
        print("✓ ALL TESTS PASSED!")
    else:
        print("✗ SOME TESTS FAILED")
    print(f"{'='*80}\n")
    
    return all_passed


def test_gradient_equivalence():
    """
    Test that gradients match between PyTorch and Triton implementations.
    """
    print("\n" + "="*80)
    print("Testing Gradient Equivalence")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if device == 'cpu':
        print("Skipping gradient test on CPU")
        return True
    
    B, T, H, K, V = 2, 128, 4, 64, 64
    chunk_size = 64
    
    # Generate inputs with gradients
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True)
    g_base = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    
    # Clone for PyTorch version
    q_pt = q.clone().detach().requires_grad_(True)
    k_pt = k.clone().detach().requires_grad_(True)
    v_pt = v.clone().detach().requires_grad_(True)
    g_base_pt = g_base.clone().detach().requires_grad_(True)
    
    # Apply logsigmoid (this is what the actual layer does)
    g = F.logsigmoid(g_base)
    g_pt = F.logsigmoid(g_base_pt)
    
    scale = K ** -0.5
    
    # Forward pass - Triton
    print("Running Triton forward and backward...")
    o_triton, _ = chunk_gla(q, k, v, g, scale=scale)
    loss_triton = o_triton.sum()
    loss_triton.backward()
    
    # Forward pass - PyTorch
    print("Running PyTorch forward and backward...")
    o_pytorch, _ = chunk_gla_pytorch(q_pt, k_pt, v_pt, g_pt, scale=scale, chunk_size=chunk_size)
    loss_pytorch = o_pytorch.sum()
    loss_pytorch.backward()
    
    # Compare gradients
    print("\nComparing gradients...")
    
    grad_names = ['q', 'k', 'v', 'g_base']
    grad_triton = [q.grad, k.grad, v.grad, g_base.grad]
    grad_pytorch = [q_pt.grad, k_pt.grad, v_pt.grad, g_base_pt.grad]
    
    all_close = True
    atol = 1e-3
    rtol = 1e-2
    
    for name, g_tri, g_pt in zip(grad_names, grad_triton, grad_pytorch):
        if g_tri is None or g_pt is None:
            print(f"  {name}: Gradient is None")
            all_close = False
            continue
        
        diff = (g_tri - g_pt).abs()
        rel_diff = diff / (g_tri.abs() + 1e-8)
        
        close = torch.allclose(g_tri, g_pt, atol=atol, rtol=rtol)
        
        print(f"\n  {name} gradient:")
        print(f"    Abs diff: mean={diff.mean():.6e}, max={diff.max():.6e}")
        print(f"    Rel diff: mean={rel_diff.mean():.6e}, max={rel_diff.max():.6e}")
        print(f"    Close? {close}")
        
        if not close:
            all_close = False
    
    print(f"\n{'='*40}")
    if all_close:
        print("✓ GRADIENT TEST PASSED")
    else:
        print("✗ GRADIENT TEST FAILED")
    print(f"{'='*40}\n")
    
    return all_close


if __name__ == "__main__":
    # Test forward pass
    forward_passed = test_chunk_gla_equivalence()
    
    # Test gradients
    # gradient_passed = test_gradient_equivalence()
    
    # Overall result
    print("\n" + "="*80)
    print("OVERALL RESULTS")
    print("="*80)
    print(f"Forward pass: {'✓ PASSED' if forward_passed else '✗ FAILED'}")
    # print(f"Gradients:    {'✓ PASSED' if gradient_passed else '✗ FAILED'}")
    print("="*80)

