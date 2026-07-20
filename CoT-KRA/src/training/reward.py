"""
Composite reward function for aspect-level sentiment analysis GRPO alignment
(Section III-F-3, Eq. 59-62).

R = lambda_o * R_format + lambda_a * R_valid + lambda_s * R_sentiment

R_format:    hard penalty for text failing a required output-format regex (Eq. 60)
R_valid:     the final answer label must be one of the predefined polarities (Eq. 61)
R_sentiment: the PRIMARY driving signal -- feed the sampled reasoning chain through the
             (frozen, Phase-A-trained) downstream CoT-KRA network and reward/penalize
             based on whether its KAN prediction matches ground truth (Eq. 62)
"""
import re
from dataclasses import dataclass
from typing import List, Optional

import torch

VALID_LABELS = {"positive", "neutral", "negative"}

# Expected output format: reasoning wrapped in <reasoning>...</reasoning>, final answer in
# <answer>...</answer>, matching the "specific tags to isolate reasoning from final result"
# described in Section III-F-1.
OUTPUT_FORMAT_RE = re.compile(
    r"<reasoning>(.*?)</reasoning>\s*<answer>\s*(\w+)\s*</answer>", re.DOTALL | re.IGNORECASE
)


@dataclass
class RewardWeights:
    lambda_format: float = 0.2   # lambda_o
    lambda_valid: float = 0.2     # lambda_a
    lambda_sentiment: float = 0.6  # lambda_s


def format_reward(generated_text: str) -> float:
    """Eq. (60): hard penalty for malformed output."""
    return 1.0 if OUTPUT_FORMAT_RE.search(generated_text) else -1.0


def extract_answer_label(generated_text: str) -> Optional[str]:
    match = OUTPUT_FORMAT_RE.search(generated_text)
    if not match:
        return None
    return match.group(2).strip().lower()


def validity_reward(generated_text: str) -> float:
    """Eq. (61): the answered label must belong to the predefined polarity set."""
    label = extract_answer_label(generated_text)
    if label is None:
        return -1.0
    return 1.0 if label in VALID_LABELS else -1.0


def sentiment_accuracy_reward(kan_pred_label: str, ground_truth_label: str) -> float:
    """Eq. (62): primary reward -- match between downstream KAN prediction (obtained by
    running the sampled reasoning chain through the frozen CoT-KRA network) and the true
    label. Match -> high reward; mismatch -> heavy penalty."""
    return 2.0 if kan_pred_label == ground_truth_label else -2.0


def composite_reward(
    generated_texts: List[str],
    kan_pred_labels: List[str],
    ground_truth_labels: List[str],
    weights: RewardWeights = RewardWeights(),
) -> torch.Tensor:
    """
    generated_texts: list of N_G sampled reasoning+answer strings for one input q
    kan_pred_labels: downstream KAN's predicted label after re-encoding each sample's
                     reasoning chain (obtained by re-running the Phase-A-frozen CoT-KRA
                     network -- see training/alternating_loop.py)
    ground_truth_labels: repeated ground-truth label for the sample, length N_G
    """
    rewards = []
    for gen, kan_pred, gt in zip(generated_texts, kan_pred_labels, ground_truth_labels):
        r_format = format_reward(gen)
        r_valid = validity_reward(gen)
        r_sentiment = sentiment_accuracy_reward(kan_pred, gt)
        total = (
            weights.lambda_format * r_format
            + weights.lambda_valid * r_valid
            + weights.lambda_sentiment * r_sentiment
        )
        rewards.append(total)
    return torch.tensor(rewards, dtype=torch.float32)
