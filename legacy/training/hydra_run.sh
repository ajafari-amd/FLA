export WANDB_API_KEY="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"

# Original HyDRA model training
# - Uses HydraChunkwiseAttention with proper chunk_size=64
# - ~340M parameters
# - Should be more memory efficient than hydra2

bash train.sh \
  type=hydra \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=64 \
  update=1 \
  warmup=1024 \
  steps=20480 \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra_340M-10B \
  project=fla \
  model=configs/hydra_340M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

