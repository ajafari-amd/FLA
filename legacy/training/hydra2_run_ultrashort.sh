export WANDB_API_KEY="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"

# Ultra-short context for testing if token mode works at all
# - context=128 (very short!)
# - batch=2
# - update=32 (high accumulation to maintain effective batch)
# - token mode

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=2 \
  update=32 \
  warmup=1024 \
  steps=20480 \
  context=128 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_340M-10B-ultrashort \
  project=fla \
  model=configs/hydra2_340M_v2.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT-ultrashort \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  attn_mode=token \
  grad_checkpoint=true

