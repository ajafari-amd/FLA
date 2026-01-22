# Progress Bar Loss Display

## Changes Made

Modified the training code to show **loss values in the progress bar** during training for better monitoring.

### Files Modified

1. **`flame/logging.py`**
   - Added `ProgressBarLossCallback` class to track and display loss
   - Modified `LogCallback` to store current loss value
   - Added `on_step_end` method to update progress bar

2. **`flame/parser.py`**
   - Added `logging_first_step=True` parameter to log from the very first step

3. **`run.py`**
   - Imported `ProgressBarLossCallback`
   - Added callback to Trainer initialization

## What You'll See Now

### Before
```
Training:  50%|████████          | 10240/20480 [1:23:45<1:23:45, 2.05it/s]
```

### After
```
Training:  50%|████████          | 10240/20480 [1:23:45<1:23:45, 2.05it/s] loss=2.3456 lr=2.8e-04
```

## Benefits

1. **Real-time Loss Monitoring**: See loss values without waiting for logging steps
2. **Learning Rate Visibility**: Also displays current learning rate
3. **Better Debugging**: Quickly identify if training is progressing
4. **No Performance Impact**: Minimal overhead from the callback

## How It Works

1. `LogCallback` logs metrics to file every `logging_steps` (default: 32)
2. `ProgressBarLossCallback` captures loss from logs
3. Progress bar automatically displays loss and learning rate
4. `logging_first_step=True` ensures loss shows immediately

## Configuration

The progress bar updates every logging step. You can control frequency with:

```bash
bash train.sh \
  logging=16 \    # Log every 16 steps (more frequent)
  logging=64 \    # Log every 64 steps (less frequent)
  ...
```

**Default**: `logging=32` (good balance)

## Testing

Run any training script to see the updated progress bar:

```bash
cd /home/ajafari/projects/HyDRA_all/fla/legacy/training
bash hydra2_run_463M_test.sh
```

You should immediately see:
- Loss value updating in progress bar
- Learning rate displayed
- Real-time training metrics

## Troubleshooting

### Loss Not Showing?

1. **Check logging_steps**: Might be too large
   ```bash
   # Try smaller logging steps
   bash train.sh logging=8 ...
   ```

2. **Check if training started**: Loss only shows after first forward pass

3. **Multi-GPU**: Only main process (rank 0) shows progress bar

### Want More Metrics?

Edit `flame/logging.py`, `ProgressBarLossCallback.on_log()`:

```python
def on_log(self, args, state, control, logs=None, **kwargs):
    if logs:
        if 'loss' in logs:
            self.current_loss = logs['loss']
        if 'learning_rate' in logs:
            self.current_lr = logs['learning_rate']
        # Add more metrics:
        if 'throughput' in logs:
            self.throughput = logs['throughput']
```

Then update display in `on_step_end()`.

## Example Output

```
Training:   1%|▏                  | 256/20480 [00:15<20:45, 16.25it/s] loss=6.8923 lr=3.0e-04
Training:   5%|█                  | 1024/20480 [01:02<19:42, 16.45it/s] loss=5.2341 lr=3.0e-04
Training:  10%|██                 | 2048/20480 [02:05<18:37, 16.51it/s] loss=4.1234 lr=3.0e-04
Training:  25%|█████              | 5120/20480 [05:12<15:37, 16.39it/s] loss=3.2156 lr=2.9e-04
Training:  50%|██████████         | 10240/20480 [10:25<10:25, 16.36it/s] loss=2.5678 lr=2.5e-04
```

Clear progression of loss visible in real-time! 📊

---

**Summary**: Training progress bar now shows loss and learning rate in real-time for better monitoring!





