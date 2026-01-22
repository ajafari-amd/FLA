bash train_rotary_gla.sh \
  type=rotary_gla \
  lr=3e-5 \
  scheduler=cosine_with_min_lr \
  batch=32 \
  update=2 \
  warmup=128 \
  steps=20480 \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=exp/rotary_gla-340M-10B \
  project=fla \
  model=configs/rotary_gla_340M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train


  # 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


  # wandb_v1_2M5VB9nLjmLGRK0FFpLRhhPTQQU