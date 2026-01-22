export WANDB_API_KEY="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"

# True 340M parameter configuration
# Using hydra2_340M_true.json which should be ~340M params
# With moderate batch size and gradient checkpointing

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=24 \
  update=2 \
  warmup=1024 \
  steps=20480 \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_340M-10B-v3 \
  project=fla \
  model=configs/hydra2_340M_true.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

