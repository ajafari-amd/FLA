export WANDB_API_KEY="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"

# Smaller 200M model with chunk mode
# - ~200M parameters (smaller than 340M)
# - chunk mode
# - Should have better memory footprint

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=8 \
  update=8 \
  warmup=1024 \
  steps=20480 \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_200M-10B \
  project=fla \
  model=configs/hydra2_200M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT-200M \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

