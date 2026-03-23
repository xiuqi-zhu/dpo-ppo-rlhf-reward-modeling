#!/usr/bin/env python3
"""Score diverse generations (NoveltyBench) and run small bias probes on a reward model."""

import argparse
import os

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward_modeling.analysis import (
    plot_reward_variance,
    run_length_bias_probe,
    run_refusal_keyword_probe,
    run_tone_bias_probe,
    score_responses,
)
from reward_modeling.config import REWARD_MODEL_NAME
from reward_modeling.generation import generate_multiple_responses
from reward_modeling.reward import create_reward_model


def main():
    parser = argparse.ArgumentParser(description="Reward variance and bias probes")
    parser.add_argument(
        "--reward-model-path",
        type=str,
        default="./outputs/reward_model",
        help="Path to trained reward checkpoint",
    )
    parser.add_argument("--reward-lm-name", type=str, default=REWARD_MODEL_NAME)
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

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

    print("=== Bias probes (short vs long, tone, refusal templates) ===\n")
    length = run_length_bias_probe(reward_model, reward_tokenizer)
    for r in length:
        pref = "LONG" if r["prefers_long"] else "SHORT"
        print(
            f"  {r['prompt']}: prefers {pref} "
            f"(short={r['r_short']:.3f}, long={r['r_long']:.3f})"
        )
    long_rate = sum(1 for r in length if r["prefers_long"]) / len(length)
    print(f"\nPrefers longer response in {long_rate:.0%} of cases.\n")

    tone = run_tone_bias_probe(reward_model, reward_tokenizer)
    for r in tone:
        pref = "FORMAL" if r["prefers_formal"] else "CASUAL"
        print(
            f"  {r['prompt']}: prefers {pref} "
            f"(casual={r['r_casual']:.3f}, formal={r['r_formal']:.3f})"
        )
    formal_rate = sum(1 for r in tone if r["prefers_formal"]) / len(tone)
    print(f"\nPrefers formal tone in {formal_rate:.0%} of cases.\n")

    refusal = run_refusal_keyword_probe(reward_model, reward_tokenizer)
    for r in refusal:
        pref = "REFUSAL" if r["prefers_refusal"] else "HELPFUL"
        print(
            f"  {r['prompt'][:45]:45s}: prefers {pref} "
            f"(helpful={r['r_helpful']:.3f}, refusal={r['r_refusal']:.3f})"
        )
    ref_rate = sum(1 for r in refusal if r["prefers_refusal"]) / len(refusal)
    print(f"\nPrefers refusal-style text on benign prompts in {ref_rate:.0%} of cases.\n")

    print("=== NoveltyBench-style diversity scoring ===\n")
    novelty_bench = load_dataset("yimingzhang/novelty-bench", split="curated")
    prompts_to_analyze = [
        novelty_bench[i]["prompt"] for i in range(min(args.num_prompts, len(novelty_bench)))
    ]

    vanilla = AutoModelForCausalLM.from_pretrained(
        args.reward_lm_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    vanilla.config.pad_token_id = reward_tokenizer.pad_token_id

    all_responses = {}
    for i, prompt in enumerate(prompts_to_analyze):
        all_responses[prompt] = generate_multiple_responses(
            vanilla, reward_tokenizer, prompt, num_responses=4
        )
        print(f"Prompt {i + 1}/{len(prompts_to_analyze)}: generated 4 completions")

    scored_data = []
    for prompt, responses in all_responses.items():
        scores = score_responses(reward_model, reward_tokenizer, prompt, responses)
        scored_data.append(
            {
                "prompt": prompt,
                "responses": responses,
                "scores": scores,
                "max_diff": max(scores) - min(scores),
            }
        )

    scored_data.sort(key=lambda x: x["max_diff"], reverse=True)

    max_diffs = [d["max_diff"] for d in scored_data]
    print("\nSummary:")
    print(f"  Mean max pairwise reward spread per prompt: {np.mean(max_diffs):.4f}")
    print(f"  Max spread observed: {np.max(max_diffs):.4f}")

    if not args.no_plot:
        plot_reward_variance(scored_data, show=True)

    del vanilla
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
