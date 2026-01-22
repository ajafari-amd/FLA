export WANDB_API_KEY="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"

# Low-memory training configuration
# - Smaller model (~340M)
# - Reduced batch size (8 per device)
# - Shorter context (1024 instead of 2048)
# - Gradient checkpointing enabled
# - Higher gradient accumulation to maintain effective batch size

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=8 \
  update=8 \
  warmup=1024 \
  steps=20480 \
  context=1024 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_340M-10B-lowmem \
  project=fla \
  model=configs/hydra2_340M_v2.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

