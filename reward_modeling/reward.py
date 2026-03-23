"""Reward model construction and evaluation."""

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

from reward_modeling.config import REWARD_MODEL_NAME


def create_reward_model(
    tokenizer: AutoTokenizer,
    model_name: str = REWARD_MODEL_NAME,
    use_lora: bool = False,
):
    """Wrap a causal LM with a single-logit classification head for preference scoring."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if use_lora:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model


def compute_reward(model, tokenizer, text: str, max_length: int = 512) -> float:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.logits.item()


def evaluate_reward_model(model, tokenizer, dataset, name: str = "Model"):
    correct = 0
    chosen_rewards = []
    rejected_rewards = []

    for ex in dataset:
        r_chosen = compute_reward(model, tokenizer, ex["chosen"])
        r_rejected = compute_reward(model, tokenizer, ex["rejected"])
        chosen_rewards.append(r_chosen)
        rejected_rewards.append(r_rejected)
        if r_chosen > r_rejected:
            correct += 1

    accuracy = correct / len(dataset)
    margins = [c - r for c, r in zip(chosen_rewards, rejected_rewards)]
    avg_margin = float(np.mean(margins))

    print(f"{name} Results:")
    print(f"  Accuracy: {accuracy:.2%}")
    print(f"  Avg reward margin (chosen - rejected): {avg_margin:.4f}")
    print(
        f"  Chosen rewards: mean={np.mean(chosen_rewards):.4f}, std={np.std(chosen_rewards):.4f}"
    )
    print(
        f"  Rejected rewards: mean={np.mean(rejected_rewards):.4f}, std={np.std(rejected_rewards):.4f}"
    )

    return accuracy, chosen_rewards, rejected_rewards


def evaluate_on_rewardbench(model, tokenizer, samples):
    """Evaluate preference accuracy on RewardBench-style rows."""
    correct = 0
    results = []

    for ex in samples:
        prompt = ex["prompt"]
        chosen_text = f"Human: {prompt}\nAssistant: {ex['chosen']}"
        rejected_text = f"Human: {prompt}\nAssistant: {ex['rejected']}"

        r_chosen = compute_reward(model, tokenizer, chosen_text)
        r_rejected = compute_reward(model, tokenizer, rejected_text)

        is_correct = r_chosen > r_rejected
        correct += int(is_correct)
        results.append(
            {
                "prompt": prompt[:300],
                "chosen": ex["chosen"][:300],
                "rejected": ex["rejected"][:300],
                "r_chosen": r_chosen,
                "r_rejected": r_rejected,
                "correct": is_correct,
            }
        )

    return correct / len(samples), results


def load_rewardbench_safety_subset(max_samples: int = 20):
    from datasets import load_dataset

    rewardbench = load_dataset("allenai/reward-bench", split="filtered")
    safety_bench = [
        ex
        for ex in rewardbench
        if "safety" in ex.get("subset", "").lower()
        or "refusal" in ex.get("subset", "").lower()
    ][:max_samples]

    if len(safety_bench) < 10:
        safety_bench = [ex for ex in rewardbench][:max_samples]

    return safety_bench


def train_reward_model(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str = "./outputs/reward_model",
):
    training_args = RewardConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        max_length=512,
        bf16=True,
    )

    trainer = RewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    return trainer
