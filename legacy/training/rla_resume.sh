bash train_rla.sh \
  type=rla \
  lr=3e-4 \
  scheduler=cosine_with_min_lr \
  batch=32 \
  update=2 \
  warmup=1024 \
  steps=20480 \
  context=2048 \
  gpus=8 \
  nodes=1 \
  path=exp/rla-340M-10B \
  project=fla \
  model=configs/rla_340M.json \
  data=HuggingFaceFW/fineweb-edu \
  name=sample-10BT \
  cache=data/HuggingFaceFW/fineweb-edu/sample-10BT/train \
  checkpoint=exp/rla-340M-10B/checkpoint-14336
