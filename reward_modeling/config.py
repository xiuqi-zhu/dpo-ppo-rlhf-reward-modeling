"""Default hyperparameters and model names."""

# Reward model (sequence classification head on a small LM)
REWARD_MODEL_NAME = "Qwen/Qwen3-0.6B"

# DPO policy / reference (separate smaller LM is common for faster iteration)
DPO_BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B"

NUM_TRAIN_SAMPLES = 1000
NUM_EVAL_SAMPLES = 200

SEED = 42
