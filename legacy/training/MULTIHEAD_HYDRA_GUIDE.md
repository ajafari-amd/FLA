# Adding Multi-Head Support to Original HyDRA

## Overview

Making the original HyDRA multi-head requires significant modifications to `hydra.py` and `hydra_chunkwise.py`. Here's the complete approach:

## Current Status

✅ **Config Updated**: Added `num_heads` parameter to `HydraConfig`

❌ **Layer Not Updated**: `HydraAttention` and `HydraChunkwiseAttention` still single-head

## Architecture Changes Needed

### Current (Single-Head)
```
Input: (batch, seq_len, hidden_size=1024)
  ↓
State: (batch, state_row_dim=128, state_col_dim=128)
  ↓
Output: (batch, seq_len, hidden_size=1024)
```

### Proposed (Multi-Head)
```
Input: (batch, seq_len, hidden_size=1024)
  ↓ Split across heads
Heads: 8 parallel heads, each with:
  - State: (batch, 8, state_row_dim=128, state_col_dim=128)
  - Each head processes hidden_size/8 = 128 dimensions
  ↓ Concatenate heads
Output: (batch, seq_len, hidden_size=1024)
```

## Implementation Approach

### Option 1: Wrap Existing HyDRA (Easier)
Create a multi-head wrapper that:
1. Splits input across heads
2. Runs each head through separate `HydraAttention` instances
3. Concatenates outputs

**Pros:** Minimal changes to existing code
**Cons:** Not as efficient, more memory

### Option 2: Modify HyDRA Internals (Better)
Modify `HydraAttention` to natively support multiple heads:
1. Add head dimension to all projections
2. Process all heads in parallel (batch across head dimension)
3. Similar to how HyDRA2 does it

**Pros:** More efficient, cleaner
**Cons:** Requires rewriting core logic

## Detailed Changes for Option 2

### 1. Modify `HydraAttention.__init__`

Add these parameters:
```python
def __init__(
    self,
    hidden_size: int = 2048,
    num_heads: int = 8,  # NEW
    state_row_dim: int = 128,  # Per head
    state_col_dim: int = 128,  # Per head
    ...
):
    self.num_heads = num_heads
    self.head_input_dim = hidden_size // num_heads
    
    # Projections now output for all heads
    self.k_proj = nn.Linear(hidden_size, num_heads * state_row_dim, bias=False)
    self.v_proj = nn.Linear(hidden_size, num_heads * state_col_dim, bias=False)
    ...
```

### 2. Modify State Initialization

Change from:
```python
state = torch.zeros(batch, state_row_dim, state_col_dim)
```

To:
```python
state = torch.zeros(batch, num_heads, state_row_dim, state_col_dim)
```

### 3. Modify Transport Operations

Update Cayley transforms to work per-head:
```python
# Before: (B, state_dim, state_dim)
# After: (B, num_heads, state_dim, state_dim)
```

### 4. Modify Read/Write Operations

Update to handle head dimension:
```python
# Write: H += alpha * k @ v^T
# Shape: (B, num_heads, row_dim, col_dim)
k_t = k[:, :, head_idx]  # (B, num_heads, row_dim)
v_t = v[:, :, head_idx]  # (B, num_heads, col_dim)
write = alpha * (k_t.unsqueeze(-1) @ v_t.unsqueeze(-2))
```

### 5. Update Chunkwise Implementation

`ParallelPathMixer` in `hydra_chunkwise.py` needs similar changes:
- Add num_heads parameter
- Reshape all operations to include head dimension
- Process chunks with head dimension

## Recommendation

**I recommend Option 2** (modifying HyDRA internals) because:
1. More efficient (single forward pass)
2. Better memory usage
3. Consistent with HyDRA2 architecture
4. Easier to maintain

However, **this is a substantial refactor** (~500+ lines of changes across 2 files).

## Alternative: Use HyDRA2

Since HyDRA2 **already has**:
- ✅ Multi-head support
- ✅ True chunking (we just integrated it!)
- ✅ Configurable chunk_size
- ✅ Contiguity fixes

**You're already training the multi-head version right now with HyDRA2!**

## What Would You Like to Do?

### Choice A: Continue with HyDRA2 (Recommended)
- You already have multi-head + chunking working
- Training script: `hydra2_run_463M_test.sh`
- Just adjust `chunk_size` as needed

### Choice B: Implement Multi-Head HyDRA from Scratch
- I can help you implement Option 2 above
- Will take significant time and testing
- Risk of bugs in the implementation

### Choice C: Quick Wrapper Approach
- Create a `MultiHeadHydraWrapper` that runs multiple single-head HyDRAs
- Faster to implement, less efficient
- Good for quick experiments

## My Recommendation

**Stick with HyDRA2!** You've already solved the main issues:
- ✅ Multi-head: 7 heads working
- ✅ Chunking: Proper chunk-wise processing (chunk_size configurable)
- ✅ Memory: Efficient with contiguity fixes
- ✅ Speed: Fast training

The only reason to modify original HyDRA would be if you specifically need the exact original implementation structure, but functionally HyDRA2 is superior.

---

**What would you like to do?** Let me know and I can proceed accordingly!





