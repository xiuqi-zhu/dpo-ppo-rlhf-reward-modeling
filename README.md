# DPO, PPO, and RLHF — Reward Modeling (simple demo)

Small, self-contained project that trains a **preference reward model** on [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF), runs optional **RewardBench** checks, fine-tunes a policy with **DPO** ([TRL](https://github.com/huggingface/trl)), and includes lightweight **analysis** (response diversity scoring + bias probes). It is meant as a compact codebase for experiments, not a production RLHF stack.

## Layout

| Path | Role |
|------|------|
| `reward_modeling/config.py` | Default model names and sample sizes |
| `reward_modeling/data.py` | Preference / DPO dataset loading |
| `reward_modeling/reward.py` | Reward model, training helper, evaluations |
| `reward_modeling/generation.py` | Chat-template generation |
| `reward_modeling/analysis.py` | Novelty-style scoring, plots, bias probes |
| `scripts/train_reward_model.py` | End-to-end reward training + eval |
| `scripts/train_dpo.py` | DPO run + before/after reward scores |
| `scripts/analyze_rewards.py` | Diversity + bias experiments |

## Setup

```bash
cd dpo-ppo-rlhf-reward-modeling
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

You need a **GPU** with enough memory for small Qwen checkpoints (BF16). Log in to Hugging Face if a dataset or model requires it:

```bash
huggingface-cli login
```

## Usage

**1. Train the reward model** (writes tokenizer + weights under `./outputs/reward_model`):

```bash
python scripts/train_reward_model.py --output-dir ./outputs/reward_model
```

**2. Run DPO** on a separate smaller base model (default `Qwen/Qwen2.5-0.5B`), then compare a few eval prompts with the frozen reference model:

```bash
python scripts/train_dpo.py --reward-model-path ./outputs/reward_model
```

**3. Analyze** reward spread across diverse generations and run fixed bias probes:

```bash
python scripts/analyze_rewards.py --reward-model-path ./outputs/reward_model
```

Use `python scripts/<script>.py --help` for options (sample counts, skipping baseline, etc.).

## PPO vs DPO (short)

- **DPO** optimizes preferences directly against a reference policy without an explicit RL loop; it is simpler and stable for modest budgets.
- **PPO-based RLHF** typically uses a learned **reward model** to score on-policy rollouts and updates the policy with PPO; it is more flexible but heavier to tune.

The reward model you train here is the same kind of scorer that would supply **non-stationary rewards** during PPO RLHF (with KL penalties and reward normalization as in standard pipelines).

## License

Educational / research use. Third-party models and datasets follow their respective licenses.
