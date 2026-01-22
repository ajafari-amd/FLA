"""
Benchmark PyTorch (naive) vs PyTorch (optimized) vs Triton implementations and visualize results.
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
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def benchmark_implementation(impl_func, q, k, v, g, scale, h0, name, num_warmup=5, num_runs=20):
    """Benchmark a single implementation."""
    device = q.device
    
    # Warmup
    print(f"  Running {num_warmup} warmup iterations...")
    for _ in range(num_warmup):
        _ = impl_func(q.clone(), k.clone(), v.clone(), g.clone(), 
                     scale=scale, initial_state=h0.clone() if h0 is not None else None,
                     output_final_state=True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark
    print(f"  Running {num_runs} benchmark iterations...")
    times = []
    for _ in range(num_runs):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = impl_func(q.clone(), k.clone(), v.clone(), g.clone(),
                     scale=scale, initial_state=h0.clone() if h0 is not None else None,
                     output_final_state=True)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"  {name}: {mean_time:.3f} ± {std_time:.3f} ms")
    
    return mean_time, std_time


def benchmark_all_implementations():
    """Benchmark and compare all three implementations."""
    print("=" * 80)
    print("Benchmarking GLA: PyTorch (Naive) vs PyTorch (Optimized) vs Triton")
    print("=" * 80)
    
    # Test configurations
    configs = [
        ("Small (B=1, T=128)", 1, 128, 4, 64, 64, 64),
        ("Medium (B=2, T=256)", 2, 256, 4, 64, 64, 64),
        ("Large (B=2, T=512)", 2, 512, 4, 64, 64, 64),
        ("Extra Large (B=4, T=512)", 4, 512, 4, 64, 64, 64),
    ]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    results = []
    
    for config_name, B, T, H, K, V, chunk_size in configs:
        print(f"\n{'='*80}")
        print(f"Config: {config_name}")
        print(f"  Batch (B): {B}, Sequence (T): {T}, Heads (H): {H}")
        print(f"  Key dim (K): {K}, Value dim (V): {V}, Chunk size: {chunk_size}")
        print(f"{'='*80}")
        
        # Generate inputs
        torch.manual_seed(42)
        q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
        g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32))
        h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
        scale = K ** -0.5
        
        config_result = {
            'name': config_name,
            'B': B, 'T': T, 'H': H, 'K': K, 'V': V, 'chunk_size': chunk_size
        }
        
        # Benchmark PyTorch Naive
        print("\n1. Benchmarking PyTorch (Naive) implementation:")
        try:
            naive_mean, naive_std = benchmark_implementation(
                chunk_gla_pytorch, q, k, v, g, scale, h0, 
                "PyTorch Naive", num_warmup=3, num_runs=10
            )
            config_result['naive_mean'] = naive_mean
            config_result['naive_std'] = naive_std
        except Exception as e:
            print(f"  PyTorch Naive failed: {e}")
            config_result['naive_mean'] = None
        
        # Benchmark PyTorch Optimized
        print("\n2. Benchmarking PyTorch (Optimized) implementation:")
        try:
            opt_mean, opt_std = benchmark_implementation(
                lambda q, k, v, g, scale, initial_state, output_final_state: 
                    chunk_gla_pytorch_optimized(q, k, v, g, scale, initial_state, 
                                              output_final_state, chunk_size),
                q, k, v, g, scale, h0,
                "PyTorch Optimized", num_warmup=5, num_runs=20
            )
            config_result['opt_mean'] = opt_mean
            config_result['opt_std'] = opt_std
            
            if naive_mean:
                speedup_vs_naive = naive_mean / opt_mean
                config_result['speedup_vs_naive'] = speedup_vs_naive
                print(f"\n  Speedup vs Naive: {speedup_vs_naive:.2f}x")
        except Exception as e:
            print(f"  PyTorch Optimized failed: {e}")
            import traceback
            traceback.print_exc()
            config_result['opt_mean'] = None
        
        # Benchmark Triton (only on CUDA)
        if device == 'cuda':
            print("\n3. Benchmarking Triton implementation:")
            try:
                triton_mean, triton_std = benchmark_implementation(
                    chunk_gla, q, k, v, g, scale, h0,
                    "Triton", num_warmup=5, num_runs=20
                )
                config_result['triton_mean'] = triton_mean
                config_result['triton_std'] = triton_std
                
                if opt_mean:
                    speedup_vs_opt = opt_mean / triton_mean
                    config_result['speedup_vs_opt'] = speedup_vs_opt
                    print(f"\n  Speedup (Optimized/Triton): {speedup_vs_opt:.2f}x")
                
                if naive_mean:
                    speedup_vs_naive_triton = naive_mean / triton_mean
                    config_result['speedup_naive_triton'] = speedup_vs_naive_triton
                    print(f"  Speedup (Naive/Triton): {speedup_vs_naive_triton:.2f}x")
            except Exception as e:
                print(f"  Triton failed: {e}")
                config_result['triton_mean'] = None
        
        results.append(config_result)
    
    return results


def plot_benchmark_results(results, output_path='benchmark_three_implementations.png'):
    """Create visualization comparing all three implementations."""
    print(f"\n{'='*80}")
    print("Creating visualization...")
    print(f"{'='*80}")
    
    # Extract data
    config_names = [r['name'] for r in results]
    naive_times = [r.get('naive_mean', 0) for r in results]
    opt_times = [r.get('opt_mean', 0) for r in results]
    triton_times = [r.get('triton_mean', 0) if r.get('triton_mean') else 0 for r in results]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Plot 1: Execution time comparison (log scale)
    x = np.arange(len(config_names))
    width = 0.25
    
    bars1 = ax1.bar(x - width, naive_times, width,
                    label='PyTorch (Naive)', color='#FF6B6B')
    bars2 = ax1.bar(x, opt_times, width,
                    label='PyTorch (Optimized)', color='#FFA500')
    bars3 = ax1.bar(x + width, triton_times, width,
                    label='Triton (CUDA)', color='#4ECDC4')
    
    ax1.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Time (milliseconds, log scale)', fontsize=12, fontweight='bold')
    ax1.set_title('GLA Implementation: Execution Time Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_names, rotation=45, ha='right')
    ax1.legend(fontsize=11)
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3, linestyle='--', which='both')
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}',
                        ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Speedup factors
    speedup_data = []
    for r in results:
        data = {
            'name': r['name'],
            'opt_vs_naive': r.get('speedup_vs_naive'),
            'triton_vs_naive': r.get('speedup_naive_triton'),
            'triton_vs_opt': r.get('speedup_vs_opt')
        }
        speedup_data.append(data)
    
    if any(d['opt_vs_naive'] for d in speedup_data):
        x2 = np.arange(len(speedup_data))
        width2 = 0.25
        
        opt_vs_naive = [d['opt_vs_naive'] if d['opt_vs_naive'] else 0 for d in speedup_data]
        triton_vs_opt = [d['triton_vs_opt'] if d['triton_vs_opt'] else 0 for d in speedup_data]
        
        bars4 = ax2.bar(x2 - width2/2, opt_vs_naive, width2,
                       label='Optimized vs Naive', color='#95E1D3')
        bars5 = ax2.bar(x2 + width2/2, triton_vs_opt, width2,
                       label='Triton vs Optimized', color='#F38181')
        
        ax2.set_xlabel('Configuration', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Speedup Factor', fontsize=12, fontweight='bold')
        ax2.set_title('Relative Performance Improvements', fontsize=14, fontweight='bold')
        ax2.set_xticks(x2)
        ax2.set_xticklabels([d['name'] for d in speedup_data], rotation=45, ha='right')
        ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='No speedup', alpha=0.7)
        ax2.legend(fontsize=11)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels
        for bars in [bars4, bars5]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax2.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.1f}x',
                            ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Chart saved to: {output_path}")
    
    return output_path


def print_summary_table(results):
    """Print formatted summary table."""
    print(f"\n{'='*100}")
    print("BENCHMARK RESULTS SUMMARY")
    print(f"{'='*100}\n")
    
    # Header
    print(f"{'Configuration':<25} {'Naive (ms)':<15} {'Optimized (ms)':<17} {'Triton (ms)':<15} {'Speedups':<25}")
    print("-" * 100)
    
    # Data rows
    for r in results:
        config = r['name']
        naive = f"{r.get('naive_mean', 0):.2f}" if r.get('naive_mean') else "N/A"
        opt = f"{r.get('opt_mean', 0):.2f}" if r.get('opt_mean') else "N/A"
        triton = f"{r.get('triton_mean', 0):.2f}" if r.get('triton_mean') else "N/A"
        
        speedups = []
        if r.get('speedup_vs_naive'):
            speedups.append(f"N→O: {r['speedup_vs_naive']:.1f}x")
        if r.get('speedup_vs_opt'):
            speedups.append(f"O→T: {r['speedup_vs_opt']:.1f}x")
        if r.get('speedup_naive_triton'):
            speedups.append(f"N→T: {r['speedup_naive_triton']:.1f}x")
        speedup_str = ", ".join(speedups) if speedups else "N/A"
        
        print(f"{config:<25} {naive:<15} {opt:<17} {triton:<15} {speedup_str:<25}")
    
    print("-" * 100)
    print("\nLegend: N=Naive, O=Optimized, T=Triton")
    print(f"{'='*100}\n")


if __name__ == "__main__":
    # Run benchmarks
    results = benchmark_all_implementations()
    
    # Print summary
    print_summary_table(results)
    
    # Create visualization
    output_file = os.path.join(os.path.dirname(__file__), 'benchmark_three_implementations.png')
    plot_benchmark_results(results, output_file)
    
    print(f"\n{'='*80}")
    print("✓ Benchmark completed successfully!")
    print(f"{'='*80}\n")

