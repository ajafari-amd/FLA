export WANDB_API_KEY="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"

# True 340M model with chunk mode
# - Using hydra2_340M_true.json (~340M params, smaller than v2's 463M)
# - chunk mode (faster than token)
# - Very aggressive memory settings
# - Shorter context (1024)

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=4 \
  update=16 \
  warmup=1024 \
  steps=20480 \
  context=1024 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_340M-10B-chunk \
  project=fla \
  model=configs/hydra2_340M_true.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT-chunk \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  grad_checkpoint=true

