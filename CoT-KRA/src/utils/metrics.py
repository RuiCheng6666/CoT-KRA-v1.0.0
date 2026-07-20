"""
Evaluation utilities matching Section IV-A: Accuracy, Macro-F1 for classification;
BLEU-4, ROUGE-L for the quality of generated reasoning chains. Also includes a simple
attention/Grad-CAM-style heatmap helper for the interpretability analysis (Section IV-F,
Fig. 4).
"""
from typing import List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sacrebleu.metrics import BLEU
from rouge_score import rouge_scorer


def classification_metrics(y_true: List[int], y_pred: List[int]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "macro_f1": f1_score(y_true, y_pred, average="macro") * 100,
    }


def generation_metrics(references: List[str], hypotheses: List[str]) -> dict:
    bleu = BLEU()
    bleu_score = bleu.corpus_score(hypotheses, [references]).score

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l_scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(references, hypotheses)]

    return {
        "bleu4": bleu_score,
        "rouge_l": float(np.mean(rouge_l_scores)) * 100,
    }


def attention_heatmap(cls_to_patch_attn: np.ndarray, grid_size: int = 7) -> np.ndarray:
    """
    Reshape a [v-1] (49-patch, 7x7 grid for ViT-B/32 @ 224px) attention vector into a 2D
    heatmap for visualization (Fig. 4a/4b style saliency maps). Purely a plotting helper,
    not used in the forward pass (the forward pass consumes the flat vector directly, see
    quality_gate.py::saliency_ratio).
    """
    assert cls_to_patch_attn.shape[-1] == grid_size * grid_size, (
        f"Expected {grid_size * grid_size} patches, got {cls_to_patch_attn.shape[-1]}"
    )
    return cls_to_patch_attn.reshape(grid_size, grid_size)


def feature_attribution_heatmap(kan_first_layer_input: np.ndarray, channel_boundaries: dict) -> dict:
    """
    Splits the KAN input-layer activation vector (post-bottleneck, dim d_B=128) into named
    modality channel blocks for a Fig.-4c-style attribution visualization. `channel_boundaries`
    should map e.g. {"text": (0, 43), "image": (43, 86), "emoji": (86, 128)} to slice ranges
    -- exact split depends on how you choose to interpret the bottleneck-compressed channels
    since the paper's bottleneck mixes all three streams together before the KAN.
    """
    return {name: kan_first_layer_input[start:end] for name, (start, end) in channel_boundaries.items()}
