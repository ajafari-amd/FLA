"""
Test to verify accuracy of the optimized PyTorch implementation.
Compares PyTorch (Optimized) against PyTorch (Naive) and Triton implementations.
"""

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn.functional as F
from fla.ops.gla import chunk_gla
from fla.ops.gla.chunk_pytorch import chunk_gla_pytorch
from fla.ops.gla.chunk_pytorch_optimized import chunk_gla_pytorch_optimized


def test_optimized_vs_naive():
    """
    Test that optimized PyTorch matches naive PyTorch implementation.
    """
    print("=" * 80)
    print("Testing: PyTorch Optimized vs PyTorch Naive")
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
    print(f"Using device: {device}\n")
    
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
        print(f"  h0: {h0.shape}, scale: {scale:.6f}")
        
        # Run naive implementation
        print(f"\n{'='*40}")
        print("Running PyTorch Naive implementation...")
        print(f"{'='*40}")
        try:
            o_naive, ht_naive = chunk_gla_pytorch(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
                chunk_size=chunk_size,
            )
            print(f"✓ Naive completed")
            print(f"  o: mean={o_naive.mean():.6f}, std={o_naive.std():.6f}")
            print(f"  ht: mean={ht_naive.mean():.6f}, std={ht_naive.std():.6f}")
        except Exception as e:
            print(f"✗ Naive failed: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
            continue
        
        # Run optimized implementation
        print(f"\n{'='*40}")
        print("Running PyTorch Optimized implementation...")
        print(f"{'='*40}")
        try:
            o_opt, ht_opt = chunk_gla_pytorch_optimized(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
                chunk_size=chunk_size,
            )
            print(f"✓ Optimized completed")
            print(f"  o: mean={o_opt.mean():.6f}, std={o_opt.std():.6f}")
            print(f"  ht: mean={ht_opt.mean():.6f}, std={ht_opt.std():.6f}")
        except Exception as e:
            print(f"✗ Optimized failed: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
            continue
        
        # Compare outputs
        print(f"\n{'='*40}")
        print("Comparing Optimized vs Naive...")
        print(f"{'='*40}")
        
        # Output comparison
        o_diff = (o_opt - o_naive).abs()
        o_rel_diff = o_diff / (o_naive.abs() + 1e-8)
        
        print(f"\nOutput (o) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {o_diff.mean():.6e}")
        print(f"    max:  {o_diff.max():.6e}")
        print(f"    std:  {o_diff.std():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {o_rel_diff.mean():.6e}")
        print(f"    max:  {o_rel_diff.max():.6e}")
        
        # Final state comparison
        ht_diff = (ht_opt - ht_naive).abs()
        ht_rel_diff = ht_diff / (ht_naive.abs() + 1e-8)
        
        print(f"\nFinal state (ht) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {ht_diff.mean():.6e}")
        print(f"    max:  {ht_diff.max():.6e}")
        print(f"    std:  {ht_diff.std():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {ht_rel_diff.mean():.6e}")
        print(f"    max:  {ht_rel_diff.max():.6e}")
        
        # Check if outputs are close
        # Use tight tolerances since both are PyTorch implementations
        atol = 1e-5  # Absolute tolerance
        rtol = 1e-4  # Relative tolerance (0.01%)
        
        o_close = torch.allclose(o_opt, o_naive, atol=atol, rtol=rtol)
        ht_close = torch.allclose(ht_opt, ht_naive, atol=atol, rtol=rtol)
        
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
            print(f"  Naive:     {o_naive[0, 0, 0, :3]}")
            print(f"  Optimized: {o_opt[0, 0, 0, :3]}")
    
    return all_passed


def test_optimized_vs_triton():
    """
    Test that optimized PyTorch matches Triton implementation.
    """
    print("\n" + "=" * 80)
    print("Testing: PyTorch Optimized vs Triton")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if device == 'cpu':
        print("WARNING: Triton kernels require CUDA. Skipping Triton tests on CPU.")
        return True
    
    # Test configurations
    configs = [
        # (B, T, H, K, V, chunk_size)
        (2, 128, 4, 64, 64, 64),
        (1, 256, 2, 32, 32, 64),
        (2, 192, 4, 64, 64, 64),
        (1, 512, 4, 128, 128, 64),
    ]
    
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
        g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32))
        h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
        scale = K ** -0.5
        
        # Run Triton implementation
        print(f"\nRunning Triton implementation...")
        try:
            o_triton, ht_triton = chunk_gla(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
            )
            print(f"✓ Triton completed")
            print(f"  o: mean={o_triton.mean():.6f}, std={o_triton.std():.6f}")
        except Exception as e:
            print(f"✗ Triton failed: {e}")
            all_passed = False
            continue
        
        # Run optimized implementation
        print(f"\nRunning PyTorch Optimized implementation...")
        try:
            o_opt, ht_opt = chunk_gla_pytorch_optimized(
                q.clone(), k.clone(), v.clone(), g.clone(),
                scale=scale,
                initial_state=h0.clone(),
                output_final_state=True,
                chunk_size=chunk_size,
            )
            print(f"✓ Optimized completed")
            print(f"  o: mean={o_opt.mean():.6f}, std={o_opt.std():.6f}")
        except Exception as e:
            print(f"✗ Optimized failed: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
            continue
        
        # Compare outputs
        print(f"\n{'='*40}")
        print("Comparing Optimized vs Triton...")
        print(f"{'='*40}")
        
        # Output comparison
        o_diff = (o_opt - o_triton).abs()
        o_rel_diff = o_diff / (o_triton.abs() + 1e-8)
        
        print(f"\nOutput (o) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {o_diff.mean():.6e}")
        print(f"    max:  {o_diff.max():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {o_rel_diff.mean():.6e}")
        print(f"    max:  {o_rel_diff.max():.6e}")
        
        # Final state comparison
        ht_diff = (ht_opt - ht_triton).abs()
        ht_rel_diff = ht_diff / (ht_triton.abs() + 1e-8)
        
        print(f"\nFinal state (ht) differences:")
        print(f"  Absolute difference:")
        print(f"    mean: {ht_diff.mean():.6e}")
        print(f"    max:  {ht_diff.max():.6e}")
        print(f"  Relative difference:")
        print(f"    mean: {ht_rel_diff.mean():.6e}")
        print(f"    max:  {ht_rel_diff.max():.6e}")
        
        # Check if outputs are close
        # Use moderate tolerances accounting for different computation orders
        atol = 2e-2  # Absolute tolerance
        rtol = 5e-2  # Relative tolerance (5%)
        
        o_close = torch.allclose(o_opt, o_triton, atol=atol, rtol=rtol)
        ht_close = torch.allclose(ht_opt, ht_triton, atol=atol, rtol=rtol)
        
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
            print(f"  Triton:    {o_triton[0, 0, 0, :3]}")
            print(f"  Optimized: {o_opt[0, 0, 0, :3]}")
    
    return all_passed


def test_gradient_equivalence():
    """
    Test that gradients match between optimized and naive implementations.
    """
    print("\n" + "=" * 80)
    print("Testing: Gradient Equivalence (Optimized vs Naive)")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    B, T, H, K, V = 2, 128, 4, 64, 64
    chunk_size = 64
    
    # Generate inputs with gradients
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True)
    g_base = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    
    # Clone for optimized version
    q_opt = q.clone().detach().requires_grad_(True)
    k_opt = k.clone().detach().requires_grad_(True)
    v_opt = v.clone().detach().requires_grad_(True)
    g_base_opt = g_base.clone().detach().requires_grad_(True)
    
    # Apply logsigmoid
    g = F.logsigmoid(g_base)
    g_opt = F.logsigmoid(g_base_opt)
    
    scale = K ** -0.5
    
    # Forward pass - Naive
    print("Running Naive forward and backward...")
    o_naive, _ = chunk_gla_pytorch(q, k, v, g, scale=scale, chunk_size=chunk_size)
    loss_naive = o_naive.sum()
    loss_naive.backward()
    
    # Forward pass - Optimized
    print("Running Optimized forward and backward...")
    o_opt, _ = chunk_gla_pytorch_optimized(q_opt, k_opt, v_opt, g_opt, scale=scale, chunk_size=chunk_size)
    loss_opt = o_opt.sum()
    loss_opt.backward()
    
    # Compare gradients
    print("\nComparing gradients...")
    
    grad_names = ['q', 'k', 'v', 'g_base']
    grad_naive = [q.grad, k.grad, v.grad, g_base.grad]
    grad_opt = [q_opt.grad, k_opt.grad, v_opt.grad, g_base_opt.grad]
    
    all_close = True
    atol = 1e-4
    rtol = 1e-3
    
    for name, g_n, g_o in zip(grad_names, grad_naive, grad_opt):
        if g_n is None or g_o is None:
            print(f"  {name}: Gradient is None")
            all_close = False
            continue
        
        diff = (g_n - g_o).abs()
        rel_diff = diff / (g_n.abs() + 1e-8)
        
        close = torch.allclose(g_n, g_o, atol=atol, rtol=rtol)
        
        print(f"\n  {name} gradient:")
        print(f"    Abs diff: mean={diff.mean():.6e}, max={diff.max():.6e}")
        print(f"    Rel diff: mean={rel_diff.mean():.6e}, max={rel_diff.max():.6e}")
        print(f"    Close? {close} (atol={atol}, rtol={rtol})")
        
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
    print("\n" + "=" * 80)
    print("ACCURACY TESTS FOR OPTIMIZED PYTORCH GLA IMPLEMENTATION")
    print("=" * 80 + "\n")
    
    # Test 1: Optimized vs Naive
    test1_passed = test_optimized_vs_naive()
    
    # Test 2: Optimized vs Triton
    test2_passed = test_optimized_vs_triton()
    
    # Test 3: Gradient equivalence
    test3_passed = test_gradient_equivalence()
    
    # Overall result
    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)
    print(f"Optimized vs Naive:   {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Optimized vs Triton:  {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    print(f"Gradient equivalence: {'✓ PASSED' if test3_passed else '✗ FAILED'}")
    print("=" * 80)
    
    all_passed = test1_passed and test2_passed and test3_passed
    
    if all_passed:
        print("\n🎉 ALL ACCURACY TESTS PASSED! 🎉")
        print("The optimized implementation is numerically correct.")
    else:
        print("\n❌ SOME TESTS FAILED")
        print("Please review the differences above.")
    
    print("=" * 80 + "\n")
    
    # Exit with appropriate code
    sys.exit(0 if all_passed else 1)

