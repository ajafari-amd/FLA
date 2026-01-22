#!/bin/bash
# Test generation with GLA checkpoint

python test_generation.py \
  --checkpoint ./legacy/training/exp/gla-340M-10B \
  --max_new_tokens 100 \
  --temperature 0.7 \
  --device cuda

