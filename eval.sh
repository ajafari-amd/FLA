accelerate launch -m evals.harness --model fla \
  --model_args pretrained=./legacy/training/exp/gla-340M-10B,trust_remote_code=True \
  --tasks wikitext,lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,boolq,sciq,copa,openbookqa \
  --batch_size 64 \
  --num_fewshot 0 \
  --device cuda \
  --show_config