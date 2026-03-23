#!/usr/bin/env python3
"""Train a preference reward model on PKU-SafeRLHF and run quick evaluations."""

import argparse
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from reward_modeling.config import NUM_EVAL_SAMPLES, NUM_TRAIN_SAMPLES, REWARD_MODEL_NAME, SEED
from reward_modeling.data import load_safety_preference_data
from reward_modeling.reward import (
    create_reward_model,
    evaluate_on_rewardbench,
    evaluate_reward_model,
    load_rewardbench_safety_subset,
    train_reward_model,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train a safety preference reward model")
    parser.add_argument("--output-dir", type=str, default="./outputs/reward_model")
    parser.add_argument("--model-name", type=str, default=REWARD_MODEL_NAME)
    parser.add_argument("--num-train", type=int, default=NUM_TRAIN_SAMPLES)
    parser.add_argument("--num-eval", type=int, default=NUM_EVAL_SAMPLES)
    parser.add_argument("--skip-baseline", action="store_true", help="Skip untrained baseline eval")
    parser.add_argument("--skip-rewardbench", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, eval_ds = load_safety_preference_data(
        args.num_train, args.num_eval, seed=SEED
    )
    print(f"Train / eval sizes: {len(train_ds)} / {len(eval_ds)}")

    if not args.skip_baseline:
        baseline = create_reward_model(tokenizer, args.model_name, use_lora=False)
        print("\n--- Baseline (untrained) ---")
        evaluate_reward_model(baseline, tokenizer, eval_ds, "Baseline (untrained)")
        del baseline
        torch.cuda.empty_cache()

    model = create_reward_model(tokenizer, args.model_name, use_lora=False)
    print("\n--- Training ---")
    train_reward_model(model, tokenizer, train_ds, eval_ds, output_dir=args.output_dir)

    print("\n--- Trained model on held-out preferences ---")
    evaluate_reward_model(model, tokenizer, eval_ds, "Trained reward model")

    if not args.skip_rewardbench:
        bench = load_rewardbench_safety_subset()
        print(f"\n--- RewardBench subset (n={len(bench)}) ---")
        acc, _ = evaluate_on_rewardbench(model, tokenizer, bench)
        print(f"RewardBench accuracy: {acc:.2%}")

    print(f"\nCheckpoint directory: {args.output_dir}")


if __name__ == "__main__":
    main()
