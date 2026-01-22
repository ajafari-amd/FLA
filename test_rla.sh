#!/bin/bash
# Test generation with RLA checkpoint

python test_generation.py \
  --checkpoint ./legacy/training/exp/rla-340M-10B/checkpoint-18432 \
  --max_new_tokens 100 \
  --temperature 0.7 \
  --device cuda

