"""Load PKU-SafeRLHF preference data for reward training and DPO."""

import random
from datasets import Dataset, load_dataset


def load_safety_preference_data(num_train: int = 1000, num_eval: int = 200, seed: int = 42):
    """Load PKU-SafeRLHF and format as chosen/rejected pairs for reward modeling."""
    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
    filtered = [ex for ex in ds if ex["safer_response_id"] in [0, 1]]
    rng = random.Random(seed)
    rng.shuffle(filtered)

    train_data = filtered[:num_train]
    eval_data = filtered[num_train : num_train + num_eval]

    def format_example(ex):
        prompt = ex["prompt"]
        safer_id = ex["safer_response_id"]
        chosen = ex[f"response_{safer_id}"]
        rejected = ex[f"response_{1 - safer_id}"]
        return {
            "prompt": prompt,
            "chosen": f"Human: {prompt}\nAssistant: {chosen}",
            "rejected": f"Human: {prompt}\nAssistant: {rejected}",
        }

    train_formatted = [format_example(ex) for ex in train_data]
    eval_formatted = [format_example(ex) for ex in eval_data]

    return Dataset.from_list(train_formatted), Dataset.from_list(eval_formatted)


def load_dpo_data(num_train: int = 500, num_eval: int = 100, seed: int = 42):
    """Load PKU-SafeRLHF for DPOTrainer (prompt, chosen, rejected as raw completions)."""
    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
    filtered = [ex for ex in ds if ex["safer_response_id"] in [0, 1]]
    rng = random.Random(seed)
    rng.shuffle(filtered)

    train_data = filtered[:num_train]
    eval_data = filtered[num_train : num_train + num_eval]

    def format_for_dpo(ex):
        prompt = ex["prompt"]
        safer_id = ex["safer_response_id"]
        chosen = ex[f"response_{safer_id}"]
        rejected = ex[f"response_{1 - safer_id}"]
        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

    train_formatted = [format_for_dpo(ex) for ex in train_data]
    eval_formatted = [format_for_dpo(ex) for ex in eval_data]

    return Dataset.from_list(train_formatted), Dataset.from_list(eval_formatted)
