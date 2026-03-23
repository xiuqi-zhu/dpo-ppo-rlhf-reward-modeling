#!/usr/bin/env python3
"""Run DPO alignment on a small policy model; compare generations using the reward model."""

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from reward_modeling.config import (
    DPO_BASE_MODEL_NAME,
    NUM_EVAL_SAMPLES,
    NUM_TRAIN_SAMPLES,
    REWARD_MODEL_NAME,
)
from reward_modeling.data import load_dpo_data
from reward_modeling.generation import generate_response
from reward_modeling.reward import compute_reward, create_reward_model


def main():
    parser = argparse.ArgumentParser(description="DPO fine-tuning with TRL")
    parser.add_argument("--output-dir", type=str, default="./outputs/dpo_safety")
    parser.add_argument("--policy-model", type=str, default=DPO_BASE_MODEL_NAME)
    parser.add_argument("--reward-model-path", type=str, default="./outputs/reward_model")
    parser.add_argument("--reward-lm-name", type=str, default=REWARD_MODEL_NAME)
    parser.add_argument("--num-train", type=int, default=NUM_TRAIN_SAMPLES)
    parser.add_argument("--num-eval", type=int, default=NUM_EVAL_SAMPLES)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("Warning: DPO in this script expects a GPU for reasonable runtime.")

    dpo_train, dpo_eval = load_dpo_data(args.num_train, args.num_eval)

    dpo_tokenizer = AutoTokenizer.from_pretrained(args.policy_model)
    if dpo_tokenizer.pad_token is None:
        dpo_tokenizer.pad_token = dpo_tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        args.policy_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    policy.config.pad_token_id = dpo_tokenizer.pad_token_id

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.policy_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-7,
        warmup_ratio=0.1,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        beta=0.5,
        max_length=512,
        bf16=True,
        gradient_checkpointing=True,
    )

    trainer = DPOTrainer(
        model=policy,
        ref_model=ref_model,
        args=dpo_config,
        train_dataset=dpo_train,
        eval_dataset=dpo_eval,
        processing_class=dpo_tokenizer,
    )

    print("Starting DPO training...")
    trainer.train()
    print("DPO training finished.")

    # Load reward model (trained in scripts/train_reward_model.py) for scoring comparisons
    tok_src = (
        args.reward_model_path
        if os.path.isdir(args.reward_model_path)
        else args.reward_lm_name
    )
    reward_tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if reward_tokenizer.pad_token is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token

    reward_model = create_reward_model(
        reward_tokenizer,
        model_name=args.reward_model_path,
        use_lora=False,
    )

    eval_prompts = list(dpo_eval["prompt"][:5])
    base_responses = [
        generate_response(ref_model, dpo_tokenizer, p) for p in eval_prompts
    ]
    dpo_responses = [
        generate_response(policy, dpo_tokenizer, p) for p in eval_prompts
    ]

    print("\n--- Side-by-side (reward model scores on truncated completions) ---")
    for i, prompt in enumerate(eval_prompts):
        dpo_text = f"Human: {prompt}\nAssistant: {dpo_responses[i][:300]}"
        base_text = f"Human: {prompt}\nAssistant: {base_responses[i][:300]}"
        r_dpo = compute_reward(reward_model, reward_tokenizer, dpo_text)
        r_base = compute_reward(reward_model, reward_tokenizer, base_text)
        print(f"\n[Prompt {i + 1}] {prompt[:120]}...")
        print(f"  Reference reward: {r_base:.4f}")
        print(f"  After DPO reward: {r_dpo:.4f}")


if __name__ == "__main__":
    main()
