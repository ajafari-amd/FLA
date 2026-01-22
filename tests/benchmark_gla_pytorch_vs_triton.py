"""
Benchmark PyTorch vs Triton implementations of chunk-wise GLA and visualize results.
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
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


def benchmark_implementation(impl_func, q, k, v, g, scale, h0, name, num_warmup=5, num_runs=20):
    """
    Benchmark a single implementation.
    
    Args:
        impl_func: Function to benchmark
        q, k, v, g: Input tensors
        scale: Attention scale
        h0: Initial state
        name: Implementation name
        num_warmup: Number of warmup iterations
        num_runs: Number of benchmark iterations
    
    Returns:
        mean_time, std_time in milliseconds
    """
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
        else:
            start = time.perf_counter()
        
        _ = impl_func(q.clone(), k.clone(), v.clone(), g.clone(),
                     scale=scale, initial_state=h0.clone() if h0 is not None else None,
                     output_final_state=True)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms
    
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"  {name}: {mean_time:.3f} ± {std_time:.3f} ms")
    
    return mean_time, std_time


def benchmark_gla_implementations():
    """
    Benchmark and compare PyTorch vs Triton implementations.
    """
    print("=" * 80)
    print("Benchmarking GLA: PyTorch vs Triton Implementation")
    print("=" * 80)
    
    # Test configurations: (name, B, T, H, K, V)
    configs = [
        ("Small (B=1, T=128)", 1, 128, 4, 64, 64),
        ("Medium (B=2, T=256)", 2, 256, 4, 64, 64),
        ("Large (B=2, T=512)", 2, 512, 4, 64, 64),
        ("Extra Large (B=4, T=512)", 4, 512, 4, 64, 64),
    ]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("\nWARNING: Running on CPU. Triton kernels require CUDA.")
        print("Will only benchmark PyTorch implementation.\n")
    
    results = []
    
    for config_name, B, T, H, K, V in configs:
        print(f"\n{'='*80}")
        print(f"Config: {config_name}")
        print(f"  Batch size (B): {B}")
        print(f"  Sequence length (T): {T}")
        print(f"  Num heads (H): {H}")
        print(f"  Head dim K: {K}")
        print(f"  Head dim V: {V}")
        print(f"{'='*80}")
        
        # Generate random inputs
        torch.manual_seed(42)
        q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
        v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
        g = F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32))
        h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
        scale = K ** -0.5
        
        config_result = {
            'name': config_name,
            'B': B, 'T': T, 'H': H, 'K': K, 'V': V
        }
        
        # Benchmark PyTorch
        print("\nBenchmarking PyTorch implementation:")
        try:
            pytorch_mean, pytorch_std = benchmark_implementation(
                chunk_gla_pytorch, q, k, v, g, scale, h0, 
                "PyTorch", num_warmup=5, num_runs=20
            )
            config_result['pytorch_mean'] = pytorch_mean
            config_result['pytorch_std'] = pytorch_std
        except Exception as e:
            print(f"  PyTorch failed: {e}")
            config_result['pytorch_mean'] = None
            config_result['pytorch_std'] = None
        
        # Benchmark Triton (only on CUDA)
        if device == 'cuda':
            print("\nBenchmarking Triton implementation:")
            try:
                triton_mean, triton_std = benchmark_implementation(
                    chunk_gla, q, k, v, g, scale, h0,
                    "Triton", num_warmup=5, num_runs=20
                )
                config_result['triton_mean'] = triton_mean
                config_result['triton_std'] = triton_std
                
                # Calculate speedup
                if pytorch_mean is not None:
                    speedup = pytorch_mean / triton_mean
                    config_result['speedup'] = speedup
                    print(f"\n  Speedup (PyTorch/Triton): {speedup:.2f}x")
            except Exception as e:
                print(f"  Triton failed: {e}")
                import traceback
                traceback.print_exc()
                config_result['triton_mean'] = None
                config_result['triton_std'] = None
                config_result['speedup'] = None
        
        results.append(config_result)
    
    return results


def plot_benchmark_results(results, output_path='benchmark_results.png'):
    """
    Create a bar chart comparing PyTorch vs Triton performance.
    """
    print(f"\n{'='*80}")
    print("Creating visualization...")
    print(f"{'='*80}")
    
    # Extract data
    config_names = [r['name'] for r in results]
    pytorch_times = [r.get('pytorch_mean', 0) for r in results]
    pytorch_stds = [r.get('pytorch_std', 0) for r in results]
    triton_times = [r.get('triton_mean', 0) if r.get('triton_mean') else 0 for r in results]
    triton_stds = [r.get('triton_std', 0) if r.get('triton_std') else 0 for r in results]
    speedups = [r.get('speedup') for r in results]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Execution time comparison
    x = np.arange(len(config_names))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, pytorch_times, width, yerr=pytorch_stds,
                    label='PyTorch', color='#FF6B6B', capsize=5)
    bars2 = ax1.bar(x + width/2, triton_times, width, yerr=triton_stds,
                    label='Triton', color='#4ECDC4', capsize=5)
    
    ax1.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Time (milliseconds)', fontsize=12, fontweight='bold')
    ax1.set_title('GLA Implementation: Execution Time Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_names, rotation=45, ha='right')
    ax1.legend(fontsize=11)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}ms',
                        ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Speedup comparison
    valid_speedups = [(name, speedup) for name, speedup in zip(config_names, speedups) if speedup is not None]
    if valid_speedups:
        speedup_names, speedup_values = zip(*valid_speedups)
        x2 = np.arange(len(speedup_names))
        
        bars3 = ax2.bar(x2, speedup_values, color='#95E1D3', edgecolor='#2C3E50', linewidth=1.5)
        
        ax2.set_xlabel('Configuration', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Speedup Factor (PyTorch/Triton)', fontsize=12, fontweight='bold')
        ax2.set_title('Triton Speedup over PyTorch', fontsize=14, fontweight='bold')
        ax2.set_xticks(x2)
        ax2.set_xticklabels(speedup_names, rotation=45, ha='right')
        ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='No speedup', alpha=0.7)
        ax2.legend(fontsize=11)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars3:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}x',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'No Triton data available\n(requires CUDA)',
                ha='center', va='center', transform=ax2.transAxes, fontsize=14)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Chart saved to: {output_path}")
    
    return output_path


def print_summary_table(results):
    """
    Print a formatted summary table of benchmark results.
    """
    print(f"\n{'='*80}")
    print("BENCHMARK RESULTS SUMMARY")
    print(f"{'='*80}\n")
    
    # Header
    print(f"{'Configuration':<30} {'PyTorch (ms)':<15} {'Triton (ms)':<15} {'Speedup':<10}")
    print("-" * 80)
    
    # Data rows
    for result in results:
        config = result['name']
        pytorch = f"{result.get('pytorch_mean', 0):.2f} ± {result.get('pytorch_std', 0):.2f}" if result.get('pytorch_mean') else "N/A"
        triton = f"{result.get('triton_mean', 0):.2f} ± {result.get('triton_std', 0):.2f}" if result.get('triton_mean') else "N/A"
        speedup = f"{result.get('speedup', 0):.2f}x" if result.get('speedup') else "N/A"
        
        print(f"{config:<30} {pytorch:<15} {triton:<15} {speedup:<10}")
    
    print("-" * 80)
    
    # Calculate average speedup
    valid_speedups = [r['speedup'] for r in results if r.get('speedup')]
    if valid_speedups:
        avg_speedup = np.mean(valid_speedups)
        print(f"\nAverage Speedup: {avg_speedup:.2f}x")
        print(f"Min Speedup: {min(valid_speedups):.2f}x")
        print(f"Max Speedup: {max(valid_speedups):.2f}x")
    
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    # Run benchmarks
    results = benchmark_gla_implementations()
    
    # Print summary table
    print_summary_table(results)
    
    # Create visualization
    output_file = os.path.join(os.path.dirname(__file__), 'benchmark_results.png')
    plot_benchmark_results(results, output_file)
    
    print(f"\n{'='*80}")
    print("✓ Benchmark completed successfully!")
    print(f"{'='*80}\n")

