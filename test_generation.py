#!/usr/bin/env python3
"""
Simple generation test for GLA/RLA checkpoints.
Tests model generation by asking: "What is the boiling temperature of water?"
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse

# Import fla to register custom model types (GLA, RLA, etc.)
import fla  # noqa


def main():
    parser = argparse.ArgumentParser(description='Test generation for GLA/RLA models')
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint (e.g., ./legacy/training/exp/gla-340M-10B or ./legacy/training/exp/rla-340M-10B/checkpoint-18432)'
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=100,
        help='Maximum number of tokens to generate'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='Sampling temperature'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to run on (cuda or cpu)'
    )
    args = parser.parse_args()

    # Set random seed for reproducibility
    torch.manual_seed(42)

    print(f"Loading model from: {args.checkpoint}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        device_map={"": args.device},
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).eval()

    print(f"Model loaded successfully!")
    print(f"Model type: {type(model).__name__}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print()

    # The question to ask
    question = "What is the boiling temperature of water?"
    
    print("=" * 70)
    print(f"Question: {question}")
    print("=" * 70)
    
    # Prepare input
    inputs = tokenizer(question, return_tensors="pt").to(args.device)
    
    # Generate response
    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and print the response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print()
    print("Full Output:")
    print("-" * 70)
    print(response)
    print("-" * 70)
    print()
    
    # Extract just the answer (everything after the question)
    if question in response:
        answer = response.split(question, 1)[1].strip()
        print("Answer:")
        print("-" * 70)
        print(answer)
        print("-" * 70)
    
    print("\nGeneration complete!")


if __name__ == "__main__":
    main()

