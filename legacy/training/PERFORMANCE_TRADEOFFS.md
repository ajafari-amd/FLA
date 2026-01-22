# HyDRA2 Training: Performance vs Memory Tradeoffs

## The Problem

We're facing a fundamental tradeoff between memory usage and training speed:

### Attention Modes Comparison

| Mode | Speed | Memory | Status |
|------|-------|--------|--------|
| `chunk` | ⚡️ Fast | 💥 OOM | Crashes on 463M model |
| `fused_recurrent` | ⚡️ Fast | 💥 OOM | Actually same as chunk (fallback) |
| `token` | 🐌 **VERY SLOW** | ✅ Fits | **5+ min per step** (unusable) |

### Why Token Mode is So Slow

The `token` mode processes each token **one-at-a-time in a Python for-loop**:

```python
for i in range(seq_len):  # 512 iterations!
    # Apply Cayley transform (expensive!)
    H = cayley_apply_lowrank(...)
    # Process token
    ...
```

With your settings:
- **512 tokens** per sequence
- **4 sequences** per device
- **20 layers** 
- **8 GPUs**

That's **~40,960 individual Cayley operations** per forward pass, all in Python!

At 5 minutes per step × 20,480 steps = **~71 days** of training! 🤯

## Solutions (Ranked by Recommendation)

### ✅ Option 1: Smaller Model (~200M) + Chunk Mode (RECOMMENDED)

**Try this first!**

A 200M parameter model should fit in memory with chunk mode and gradient checkpointing.

```bash
bash hydra2_run_200M.sh
```

**Pros:**
- Fast training (chunk mode)
- Reasonable model size for research
- Should fit in 192 GiB per GPU

**Cons:**
- Not exactly 340M parameters (but close enough for comparison)

---

### Option 2: True 340M Model + Chunk Mode

Try the actual 340M model with very conservative memory settings:

```bash
bash hydra2_run_340M_chunk.sh
```

**Settings:**
- `batch=4`, `context=1024` (reduced)
- Gradient checkpointing enabled
- May still OOM, but worth trying

---

### Option 3: Ultra-Short Sequences + Token Mode

Only for **debugging/verification** that training pipeline works:

```bash
bash hydra2_run_ultrashort.sh
```

**Settings:**
- `context=128` (very short!)
- Token mode
- Will be slow but should complete some steps

**Not suitable for real training!**

---

### ❌ Option 4: Implement Proper Chunk Kernel (Long-term)

The real solution is to implement a **true chunk-wise kernel** that doesn't fall back to `fused_recurrent_hydra_rule`.

Currently in `fla/fla/ops/hydra_rule.py`:
```python
def chunk_hydra_rule(...):
    # TODO: Actually implement chunk-wise processing
    return fused_recurrent_hydra_rule(...)  # Just a fallback!
```

This would require significant CUDA/Triton development.

---

## Memory Breakdown (For Reference)

With **463M params, batch=4, context=512, 20 layers**:

| Component | Memory |
|-----------|--------|
| Model parameters | ~2 GB |
| Optimizer states (AdamW) | ~6 GB |
| Gradients | ~2 GB |
| Activations (per layer) | ~50-100 GB |
| **With gradient checkpointing** | **~20-30 GB** |
| Cayley intermediate tensors | **~5-10 GB per timestep** |

**Total per GPU:** ~186 GB (out of 192 GB available) = **Almost Full!**

The Cayley operations create large intermediate tensors that accumulate across the sequence length, leading to OOM.

---

## Recommended Next Steps

1. **First, try the 200M model with chunk mode:**
   ```bash
   cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
   bash hydra2_run_200M.sh
   ```

2. **Monitor memory usage:**
   ```bash
   watch -n 1 rocm-smi
   ```

3. **If it works:** Scale up gradually (250M → 300M → 340M)

4. **If it still OOMs:** Further reduce batch size or context length

5. **Long-term:** Consider implementing a proper chunked kernel or using model parallelism

---

## Quick Reference

All training scripts are in `/home/ajafari/projects/HyDRA_all/fla/legacy/training/`:

- `hydra2_run_200M.sh` - 200M model, chunk mode ⭐ **START HERE**
- `hydra2_run_340M_chunk.sh` - 340M model, chunk mode, aggressive memory settings
- `hydra2_run_ultrashort.sh` - Token mode with very short sequences (debug only)
- `hydra2_run_minimal.sh` - Token mode (slow, not recommended)
- `hydra2_run_v3.sh` - 340M model, chunk mode (likely OOM)

Remember: **Gradient checkpointing is now properly enabled** in `train.sh` (we just fixed this!).

