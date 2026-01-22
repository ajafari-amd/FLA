# HyDRA2 Training - Quick Start

## ⚡ Recent Fixes Applied

**Two critical fixes have just been applied:**

1. **Gradient checkpointing now works!** 
   - Fixed `train.sh` to properly handle `grad_checkpoint=true` parameter
   - This will significantly reduce memory usage

2. **Tensor contiguity optimization!**
   - Fixed hidden memory copies in state update operations
   - Should improve both speed and memory efficiency
   - See `CONTIGUITY_FIX.md` for details

## 🚀 Recommended: Start with 200M Model

The **200M parameter model** is your best bet for successful training:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_200M.sh
```

**Why 200M?**
- Fast training (uses optimized chunk mode)
- Should fit in 192 GiB GPU memory with fixes applied
- Good enough for architecture validation
- Can scale up later if it works

## 📊 Monitor Training

In another terminal, watch GPU memory:

```bash
watch -n 1 rocm-smi
```

## ✅ If 200M Works, Try 340M

Once 200M trains successfully, try the full 340M model:

```bash
bash hydra2_run_340M_chunk.sh
```

## 📈 Training Progress

Check WandB dashboard:
- Project: `fla`
- Your runs will appear as: `hydra2.hydra2_200M-10B`, etc.

## 🐛 If Still Having Issues

### If OOM on 200M:
Try even more conservative settings:
```bash
# Edit hydra2_run_200M.sh
batch=4          # Reduce from 8
context=1024     # Reduce from 2048
update=16        # Increase from 8
```

### If Training is Slow:
- Make sure you're using `chunk` mode (not `token`)
- Check that gradient checkpointing is enabled (you'll see it in logs)
- The contiguity fixes should help with speed

### Memory Monitoring:
```bash
# Check current memory usage
rocm-smi

# Check if processes are running
ps aux | grep python | grep run.py
```

## 📁 All Training Scripts

Located in `/home/ajafari/projects/HyDRA_all/fla/legacy/training/`:

| Script | Model Size | Context | Batch | Mode | Recommended |
|--------|-----------|---------|-------|------|-------------|
| `hydra2_run_200M.sh` | ~200M | 2048 | 8 | chunk | ⭐ **START HERE** |
| `hydra2_run_340M_chunk.sh` | ~340M | 1024 | 4 | chunk | Try if 200M works |
| `hydra2_run_v3.sh` | ~340M | 2048 | 24 | chunk | Aggressive, may OOM |
| `hydra2_run_ultrashort.sh` | ~463M | 128 | 2 | token | Debug only (slow!) |

## 🎯 Success Criteria

Training is working if you see:
- Progress bar advancing (steps/sec > 0.1)
- Loss values being logged
- Memory usage stable (not growing indefinitely)
- WandB logging metrics

## 📖 More Documentation

- `CONTIGUITY_FIX.md` - Details on the tensor optimization fixes
- `PERFORMANCE_TRADEOFFS.md` - Explanation of mode tradeoffs
- `OOM_SOLUTIONS.md` - History of OOM issues and solutions
- `TRAINING_README.md` - Full training documentation

## 💡 Key Insights

1. **Token mode is unusably slow** (~71 days for full training)
2. **Chunk mode is fast but memory-intensive**
3. **The contiguity fixes should help both modes**
4. **Gradient checkpointing is essential** (now working!)
5. **Start small (200M) and scale up gradually**

---

**Ready to start? Run:**
```bash
bash hydra2_run_200M.sh
```

Good luck! 🚀

