"""
Single-sample inference for a trained CoT-KRA model: generates the LLM's CoT reasoning
+ caption + emoji parse, then runs the downstream network to produce the final polarity
(matching the Section IV-F worked example / Table VII).
"""
import argparse
import json

import numpy as np
import torch
import yaml
from PIL import Image

from src.models.encoders import PolicyLLM, RobertaTextEncoder, ClipVisionEncoder
from src.models.cot_kra import CoTKRA
from src.models.emoji_parser import EmojiAttribute
from src.prompts.templates import (
    build_text_cot_prompt,
    build_image_caption_prompt,
    build_emoji_parser_prompt,
)
from src.data.dataset import extract_emojis, ID2LABEL


def load_model(cfg_path: str, sft_checkpoint: str, cot_kra_checkpoint: str, device: str):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    text_encoder = RobertaTextEncoder(cfg["models"]["text_encoder"], device=device)
    image_encoder = ClipVisionEncoder(cfg["models"]["image_encoder"], device=device)

    policy = PolicyLLM(model_name=sft_checkpoint or cfg["models"]["policy_llm"])

    cot_kra = CoTKRA(cfg, text_encoder, image_encoder).to(device)
    if cot_kra_checkpoint:
        cot_kra.load_state_dict(torch.load(cot_kra_checkpoint, map_location=device))
    cot_kra.eval()

    return cfg, policy, cot_kra, text_encoder, image_encoder


def parse_emojis_with_llm(policy, review_text: str, emojis) -> list:
    if not emojis:
        return []
    prompt = build_emoji_parser_prompt(review_text, emojis)
    raw = policy.generate([prompt], num_return_sequences=1, temperature=0.2, max_new_tokens=512)[0]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: neutral, mid-intensity default if the LLM output isn't valid JSON.
        parsed = [{"emoji": e, "description": e, "intensity": 0.5, "polarity": "neutral"} for e in emojis]

    return [
        EmojiAttribute(
            emoji=item["emoji"],
            description=item["description"],
            intensity=float(item["intensity"]),
            polarity=item["polarity"],
        )
        for item in parsed
    ]


@torch.no_grad()
def predict(cfg_path, sft_checkpoint, cot_kra_checkpoint, text, aspect, image_path, device="cuda"):
    cfg, policy, cot_kra, text_encoder, image_encoder = load_model(
        cfg_path, sft_checkpoint, cot_kra_checkpoint, device
    )

    aligned_text = f"{text} {aspect}"
    image = Image.open(image_path).convert("RGB")
    emojis = extract_emojis(text)

    cot_prompt = build_text_cot_prompt(text, aspect)
    cot_text = policy.generate([cot_prompt], temperature=0.3, max_new_tokens=256)[0]

    caption_prompt = build_image_caption_prompt()
    caption_text = policy.generate([caption_prompt], temperature=0.3, max_new_tokens=128)[0]

    emoji_attrs = parse_emojis_with_llm(policy, text, emojis)

    sentiment_word_count = torch.tensor([0])  # plug in a sentiment lexicon match here
    total_token_count = torch.tensor([max(len(text.split()), 1)])

    out = cot_kra(
        texts=[aligned_text],
        pil_images=[image],
        raw_images_np=[np.array(image)],
        cot_texts=[cot_text],
        caption_texts=[caption_text],
        emoji_attrs=[emoji_attrs],
        sentiment_word_counts=sentiment_word_count,
        total_token_counts=total_token_count,
        device=device,
    )

    pred_label = ID2LABEL[out["preds"].item()]
    print("Reasoning chain:\n", cot_text)
    print("\nPredicted sentiment:", pred_label)
    print("Class probabilities:", out["probs"].cpu().numpy())
    return pred_label, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sft_checkpoint", default=None)
    parser.add_argument("--cot_kra_checkpoint", default=None)
    parser.add_argument("--text", required=True)
    parser.add_argument("--aspect", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    predict(
        args.config, args.sft_checkpoint, args.cot_kra_checkpoint,
        args.text, args.aspect, args.image, args.device,
    )
