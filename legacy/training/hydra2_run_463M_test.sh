export WANDB_API_KEY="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"

# Testing ~463M model with chunk mode after contiguity fixes
# This is the same config that was OOMing before
# - Model: hydra2_340M_v2.json (~463M params)
# - Mode: chunk (fast, was causing OOM before)
# - With contiguity fixes applied
# - With gradient checkpointing properly enabled

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=64 \
  update=1 \
  warmup=1024 \
  steps=20480 \
  context=1024 \
  chunk_size=32 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_463M-10B-contiguity-test \
  project=fla \
  model=configs/hydra2_340M_v2.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT-contiguity-test \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

