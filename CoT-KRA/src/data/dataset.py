"""
Dataset wrappers matching the preprocessing described in Section IV-A:
  - Aspect term A is appended to the end of review text S ("S + A").
  - Samples missing text or image are discarded.
  - Emoji symbols are extracted from raw text before/while building the aligned input.

Expected manifest format (JSON Lines), one object per line:
{
    "id": "sample_0001",
    "text": "Waited three hours and the staff acted like we were invisible... great :) )",
    "aspect": "front desk service",
    "image_path": "images/sample_0001.jpg",   # relative to cfg.paths.image_root
    "label": "negative"                          # one of positive/neutral/negative
}

Regex-based emoji extraction is used as a lightweight default; swap in `emoji` package
or a custom Unicode-range matcher for production use.
"""
import json
import os
import re
from typing import List

from PIL import Image
from torch.utils.data import Dataset

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Basic emoji unicode ranges; extend as needed for full coverage.
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


def extract_emojis(text: str) -> List[str]:
    return _EMOJI_PATTERN.findall(text)


class TourismReviewDataset(Dataset):
    """Generic loader for Twitter-2015/2017, SemEval-2017, Yelp, or TripAdvisor manifests
    that follow the schema documented above."""

    def __init__(self, manifest_path: str, image_root: str, split: str = "train"):
        self.image_root = image_root
        self.split = split
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not obj.get("text") or not obj.get("image_path"):
                    continue  # discard samples missing text or image (Section IV-A)
                self.samples.append(obj)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obj = self.samples[idx]
        text = obj["text"]
        aspect = obj["aspect"]
        aligned_text = f"{text} {aspect}"  # append aspect term A to end of S (Section IV-A)

        image_path = os.path.join(self.image_root, obj["image_path"])
        image = Image.open(image_path).convert("RGB")

        emojis = extract_emojis(text)
        label = LABEL2ID[obj["label"]] if "label" in obj else -1

        return {
            "id": obj.get("id", str(idx)),
            "text": text,
            "aspect": aspect,
            "aligned_text": aligned_text,
            "emojis": emojis,
            "image": image,
            "label": label,
        }


def collate_fn(batch):
    """Simple collate that keeps PIL images / raw text as python lists; tensorization of
    text/image happens inside the model's encoders (see src/models/cot_kra.py)."""
    return {
        "id": [b["id"] for b in batch],
        "text": [b["text"] for b in batch],
        "aspect": [b["aspect"] for b in batch],
        "aligned_text": [b["aligned_text"] for b in batch],
        "emojis": [b["emojis"] for b in batch],
        "image": [b["image"] for b in batch],
        "label": [b["label"] for b in batch],
    }


# --- Expected split sizes for sanity-checking your manifests (Section IV-A) --------------
EXPECTED_SPLIT_SIZES = {
    "twitter2015": {"train": 3179, "val": 1122, "test": 1037},
    "twitter2017": {"train": 3562, "val": 1176, "test": 1234},
    "semeval2017": {"filtered_emoji_rich": 12480},
    "yelp": {"train": 10000, "val": 2000, "test": 3000},
    "tripadvisor": {"total": 12500, "split_ratio": "8:1:1"},
}
