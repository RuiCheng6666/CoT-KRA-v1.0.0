"""
Alternating bidirectional collaborative training (Section III-G-1).

Phase A: FREEZE the policy LLM. It supplies fixed priors (TC, IC, emoji metadata).
         Train the downstream CoT-KRA discriminative network with Cross-Entropy + L2
         (Eq. 63) until it hits a local optimum for the current epoch.

Phase B: FREEZE the downstream discriminative network. It now acts purely as a reward
         evaluator. The policy LLM samples N_G reasoning paths per input; each path is
         re-encoded through the frozen CoT-KRA network to get a predicted label, which
         drives R_sentiment (Eq. 62) inside the GRPO update (grpo_train.py).

This file wires both phases together into one epoch-level driver loop.
"""
import torch
import torch.nn.functional as F

from .grpo_train import GRPOConfig, RewardWeights, make_reference_policy, run_grpo_step
from src.prompts.templates import build_text_cot_prompt
from src.data.dataset import ID2LABEL


# ----------------------------- Phase A: downstream CE + L2 (Eq. 63) -----------------------------

def phase_a_step(cot_kra_model, optimizer, batch, priors, device, l2_lambda: float = 1e-4):
    """
    priors: dict with precomputed LLM outputs for this batch (produced while the LLM was
            still in eval/inference mode before Phase A begins):
              - cot_texts, caption_texts: list[str]
              - emoji_attrs: list[list[EmojiAttribute]]
              - sentiment_word_counts, total_token_counts: LongTensor [batch]
    """
    cot_kra_model.train()
    optimizer.zero_grad()

    labels = torch.tensor(batch["label"], device=device)

    out = cot_kra_model(
        texts=batch["aligned_text"],
        pil_images=batch["image"],
        raw_images_np=[__import__("numpy").array(im) for im in batch["image"]],
        cot_texts=priors["cot_texts"],
        caption_texts=priors["caption_texts"],
        emoji_attrs=priors["emoji_attrs"],
        sentiment_word_counts=priors["sentiment_word_counts"],
        total_token_counts=priors["total_token_counts"],
        device=device,
    )

    ce_loss = F.cross_entropy(out["logits"], labels)  # Eq. (63) first term

    l2_reg = sum((p ** 2).sum() for p in cot_kra_model.parameters() if p.requires_grad)
    loss = ce_loss + l2_lambda * l2_reg  # Eq. (63)

    loss.backward()
    optimizer.step()
    return loss.item(), out["preds"]


# ----------------------------- Phase B: GRPO with frozen KAN as scorer -----------------------------

class FrozenKANScorer:
    """Wraps a frozen CoT-KRA network as a reward-evaluation callable for GRPO (Eq. 62)."""

    def __init__(self, cot_kra_model, base_sample, device):
        self.model = cot_kra_model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.base_sample = base_sample  # dict with text/image/emoji fields for ONE sample
        self.device = device

    @torch.no_grad()
    def __call__(self, extracted_label: str, full_reasoning_text: str) -> str:
        """Re-run the downstream network using the sampled reasoning chain as the CoT
        condition text, and return the network's own predicted label (not the LLM's
        stated answer) -- this is exactly what R_sentiment compares to ground truth."""
        out = self.model(
            texts=[self.base_sample["aligned_text"]],
            pil_images=[self.base_sample["image"]],
            raw_images_np=[__import__("numpy").array(self.base_sample["image"])],
            cot_texts=[full_reasoning_text],
            caption_texts=[self.base_sample.get("caption_text", "")],
            emoji_attrs=[self.base_sample.get("emoji_attrs", [])],
            sentiment_word_counts=torch.tensor([self.base_sample.get("sentiment_word_count", 0)]),
            total_token_counts=torch.tensor([self.base_sample.get("total_token_count", 1)]),
            device=self.device,
        )
        pred_id = out["preds"].item()
        return ID2LABEL[pred_id]


def phase_b_epoch(policy, cot_kra_model, dataset, cfg, device):
    """Runs one Phase B epoch: freeze cot_kra_model, GRPO-update the policy LLM."""
    ref_policy_model = make_reference_policy(policy)
    grpo_cfg = GRPOConfig(
        group_size=cfg["training"]["grpo"]["group_size"],
        clip_eps=cfg["training"]["grpo"]["clip_eps"],
        kl_beta=cfg["training"]["grpo"]["kl_beta"],
        lr=cfg["training"]["grpo"]["lr"],
    )
    reward_weights = RewardWeights(
        lambda_format=cfg["reward"]["lambda_format"],
        lambda_valid=cfg["reward"]["lambda_valid"],
        lambda_sentiment=cfg["reward"]["lambda_sentiment"],
    )

    optimizer = torch.optim.AdamW(
        [p for p in policy.model.parameters() if p.requires_grad], lr=grpo_cfg.lr
    )

    running_loss, running_reward, n = 0.0, 0.0, 0
    for sample in dataset:
        prompt = build_text_cot_prompt(sample["text"], sample["aspect"])
        scorer = FrozenKANScorer(cot_kra_model, sample, device)

        optimizer.zero_grad()
        loss_val, reward_val = run_grpo_step(
            policy, ref_policy_model, prompt, ID2LABEL[sample["label"]],
            kan_scorer_fn=scorer, cfg=grpo_cfg, reward_weights=reward_weights, device=device,
        )
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss_val
        running_reward += reward_val
        n += 1

    return running_loss / max(n, 1), running_reward / max(n, 1)


def alternating_train(policy, cot_kra_model, train_dataset, precompute_priors_fn, cfg, device, num_cycles: int = 3):
    """Top-level driver: repeats Phase A (downstream CE) then Phase B (GRPO) `num_cycles`
    times, matching the paper's alternating freeze-activate cycle."""
    downstream_optimizer = torch.optim.AdamW(
        [
            {"params": cot_kra_model.kan.parameters(), "lr": cfg["training"]["downstream"]["lr"]},
            {"params": [p for n, p in cot_kra_model.named_parameters() if "kan" not in n],
             "lr": cfg["training"]["downstream"]["encoder_lr"]},
        ],
        weight_decay=cfg["training"]["downstream"]["weight_decay"],
    )

    for cycle in range(num_cycles):
        print(f"=== Alternating cycle {cycle + 1}/{num_cycles}: Phase A (downstream CE) ===")
        for batch in train_dataset:
            priors = precompute_priors_fn(policy, batch)  # frozen-LLM inference for TC/IC/emoji
            loss, _ = phase_a_step(cot_kra_model, downstream_optimizer, batch, priors, device,
                                    l2_lambda=cfg["training"]["downstream"]["l2_lambda"])
        print(f"Phase A done, last-batch CE+L2 loss={loss:.4f}")

        print(f"=== Alternating cycle {cycle + 1}/{num_cycles}: Phase B (GRPO alignment) ===")
        avg_loss, avg_reward = phase_b_epoch(policy, cot_kra_model, train_dataset, cfg, device)
        print(f"Phase B done, avg GRPO loss={avg_loss:.4f}, avg reward={avg_reward:.4f}")
