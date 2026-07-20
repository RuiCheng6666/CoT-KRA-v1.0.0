#!/usr/bin/env bash
# Stage 1: LoRA SFT of the policy LLM on distilled DeepSeek-R1 CoT data.
set -e

export CUDA_VISIBLE_DEVICES=0,1

python -m src.training.sft_train \
  --config configs/config.yaml
