###############################
# Modified to use source instead of installed package 
import sys
import os
# Add the fla source directory to Python path to use source instead of installed package
fla_source_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, fla_source_path)
###############################

from datasets import load_from_disk
from flame.data import DataCollatorForLanguageModeling
from flame.logging import LogCallback, ProgressBarLossCallback, get_logger
from flame.parser import get_train_args
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer

import fla  # noqa

logger = get_logger(__name__)


def main():
    args = get_train_args()
    logger.info(args)

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        use_fast=args.use_fast_tokenizer,
        trust_remote_code=True,
        add_bos_token=True,
        add_eos_token=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Add pad token: {tokenizer.pad_token}")
    if args.from_config:
        logger.info("All model params are randomly initialized for from-scratch training.")
        config = AutoConfig.from_pretrained(args.model_name_or_path)
        
        # Override chunk_size if provided
        # Override chunk size if provided
        if hasattr(args, 'chunk_size') and args.chunk_size is not None:
            # For hydra2 model
            if hasattr(config, 'chunk_size'):
                logger.info(f"Overriding chunk_size from {config.chunk_size} to {args.chunk_size}")
                config.chunk_size = args.chunk_size
            # For original hydra model
            elif hasattr(config, 'hydra_chunk_size'):
                logger.info(f"Overriding hydra_chunk_size from {config.hydra_chunk_size} to {args.chunk_size}")
                config.hydra_chunk_size = args.chunk_size
        
        model = AutoModelForCausalLM.from_config(config)
    else:
        logger.info(f"Loading pretrained checkpoint {args.model_name_or_path}")
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)


    # print("="*100)  
    # print(args.model_name_or_path)
    # print("="*100)
    model.train()

    trainable_params, all_param = model.num_parameters(only_trainable=True), model.num_parameters()
    logger.info(f"% of trainable params: {trainable_params:d} / {all_param:d} = {trainable_params / all_param:.2%}")
    logger.info(f"{tokenizer}\n{model}\n{model.config}")

    logger.info(f"Loading the `{args.split}` split directly from the cache {args.cache_dir}...")
    dataset = load_from_disk(args.cache_dir)
    logger.info(f"{dataset}")
    logger.info(f"Shuffling the dataset with seed {args.seed}")
    dataset = dataset.shuffle(seed=args.seed)
    logger.info("Creating the data collator")
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, varlen=args.varlen)
    logger.info(f"{data_collator}")

    if args.lr_scheduler_type == 'cosine_with_min_lr':
        args.lr_scheduler_kwargs = {'min_lr_rate': 0.1}
    if args.lr_scheduler_type == 'warmup_stable_decay':
        args.lr_scheduler_kwargs = {
            'num_stable_steps': args.max_steps * 0.9 - args.warmup_steps,
            'num_decay_steps': args.max_steps * 0.1,
        }

    trainer = Trainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[LogCallback(), ProgressBarLossCallback()],
        train_dataset=dataset,
    )

    results = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    tokenizer.save_pretrained(trainer.args.output_dir)

    trainer.log_metrics("train", results.metrics)
    trainer.save_metrics("train", results.metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
