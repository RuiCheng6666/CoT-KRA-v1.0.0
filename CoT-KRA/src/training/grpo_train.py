"""
Stage 2: Group Relative Policy Optimization (GRPO) alignment (Section III-F-2, Eq. 55-58).

For each input q, the policy samples N_G candidate reasoning+answer sequences. Each
candidate is scored by `composite_reward` (reward.py), where the dominant R_sentiment
term comes from running the candidate's reasoning chain through the FROZEN downstream
CoT-KRA discriminative network (see alternating_loop.py for how Phase A / Phase B
freezing is orchestrated). The group mean/std of rewards forms a value-network-free
baseline (Eq. 55); the clipped, KL-penalized policy-gradient objective (Eq. 56-58)
updates only the LoRA parameters of the policy LLM.
"""
import copy
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

from .reward import composite_reward, RewardWeights, extract_answer_label


@dataclass
class GRPOConfig:
    group_size: int = 8       # N_G
    clip_eps: float = 0.2      # epsilon_c
    kl_beta: float = 0.04       # beta
    lr: float = 5e-6


def group_relative_advantage(rewards: torch.Tensor) -> torch.Tensor:
    """Eq. (55): A_i = (R_i - mean(R)) / std(R) within a sampling group of N_G candidates."""
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False).clamp(min=1e-6)
    return (rewards - mean_r) / std_r


def token_logprobs(model, tokenizer, prompt: str, completion: str, device):
    """Sum of per-token log pi_theta(y_t | q, y_<t) over the completion span only,
    i.e. the ingredients for Eq. (57)'s importance-sampling ratio."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(prompt + completion, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    completion_len = full_ids.shape[1] - prompt_ids.shape[1]

    with torch.set_grad_enabled(model.training):
        out = model(input_ids=full_ids)
        logits = out.logits[:, :-1, :]  # predict token t from position t-1
        targets = full_ids[:, 1:]

        log_probs_all = F.log_softmax(logits, dim=-1)
        gathered = torch.gather(log_probs_all, 2, targets.unsqueeze(-1)).squeeze(-1)  # [1, seq-1]

        completion_log_probs = gathered[:, -completion_len:]  # only completion tokens
    return completion_log_probs.squeeze(0)  # [completion_len]


def grpo_loss(
    policy_model,
    ref_model,
    tokenizer,
    prompt: str,
    completions: List[str],
    rewards: torch.Tensor,
    cfg: GRPOConfig,
    device,
) -> torch.Tensor:
    """Eq. (56)-(58): clipped surrogate objective + token-level reverse-KL penalty against
    the SFT reference policy, averaged across the N_G group and their token lengths."""
    advantages = group_relative_advantage(rewards).to(device)

    total_loss = 0.0
    for i, completion in enumerate(completions):
        new_logp = token_logprobs(policy_model, tokenizer, prompt, completion, device)
        with torch.no_grad():
            old_logp = new_logp.detach()  # sampling-time policy == current policy at rollout start
            ref_logp = token_logprobs(ref_model, tokenizer, prompt, completion, device)

        ratio = torch.exp(new_logp - old_logp)  # Eq. (57), token-level importance ratio
        clipped_ratio = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)

        adv_i = advantages[i]
        surrogate = torch.minimum(ratio * adv_i, clipped_ratio * adv_i)

        # Reverse-KL penalty term (Eq. 58), per-token, against the frozen reference (SFT) policy.
        kl = torch.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1  # Schulman KL estimator
        token_obj = surrogate - cfg.kl_beta * kl

        seq_len = max(len(completion), 1)
        total_loss += -token_obj.mean()  # negative: we minimize -objective; normalized per Eq.(56) 1/|y_i|

    return total_loss / len(completions)


def run_grpo_step(
    policy: "src.models.encoders.PolicyLLM",
    ref_policy_model,
    prompt: str,
    ground_truth_label: str,
    kan_scorer_fn,  # callable(reasoning_text:str) -> predicted_label:str, using FROZEN CoT-KRA
    cfg: GRPOConfig,
    reward_weights: RewardWeights,
    device,
):
    """One full GRPO update step for a single input q (Phase B of Section III-G-1)."""
    completions = policy.generate(
        [prompt], num_return_sequences=cfg.group_size, temperature=0.7, max_new_tokens=256
    )

    kan_pred_labels = [kan_scorer_fn(extract_answer_label(c) or "", c) for c in completions]
    ground_truths = [ground_truth_label] * len(completions)

    rewards = composite_reward(completions, kan_pred_labels, ground_truths, weights=reward_weights)

    loss = grpo_loss(policy.model, ref_policy_model, policy.tokenizer, prompt, completions, rewards, cfg, device)
    loss.backward()

    return loss.item(), rewards.mean().item()


def make_reference_policy(policy):
    """Deep-copies the current (post-SFT) policy to serve as the frozen KL-reference
    distribution referenced in Eq. (58)."""
    ref = copy.deepcopy(policy.model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref
