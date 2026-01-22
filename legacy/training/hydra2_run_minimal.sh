export WANDB_API_KEY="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"

# Minimal memory configuration - should work on your hardware
# Using token mode which processes one token at a time (slower but much lower memory)
# Further reduced sequence length to 512
# Batch size 4 per device

bash train.sh \
  type=hydra2 \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=4 \
  update=16 \
  warmup=1024 \
  steps=20480 \
  context=512 \
  gpus=8 \
  nodes=1 \
  path=exp/hydra2_340M-10B-minimal \
  project=fla \
  model=configs/hydra2_340M_v2.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  attn_mode=token \
  grad_checkpoint=true

