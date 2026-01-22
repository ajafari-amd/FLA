export WANDB_API_KEY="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"

bash train.sh \
  type=rotating_frame_gla \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=64 \
  update=1 \
  warmup=1024 \
  steps=10240  \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=/shared/ajafari/fla/exp/rotating_frame_gla-340M-10B_stable \
  project=fla \
  model=configs/rotating_frame_gla_340M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=/shared/ajafari/fla/data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  $CHECKPOINT_PARAM

  # checkpoint=/shared/ajafari/fla/exp/rotating_frame_gla-340M-10B \
  # 10000

