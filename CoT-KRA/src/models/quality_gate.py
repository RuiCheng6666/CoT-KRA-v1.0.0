"""
Dynamic quality-aware modality evaluation (Section III-E-1, Eq. 32-36).

Text quality Q_T: sentiment-word density + variance of parsed emoji intensities
                   (contradictory emojis -> higher variance -> boost text confidence).
Image quality Q_I: derivative-free ViT [CLS] attention-saliency ratio (no backprop /
                    Grad-CAM needed) combined with a Laplacian-variance blur penalty.
Both are normalized into cross-modal interaction weights w1 (text-dominant) and
w2 (image-dominant) via a temperature-scaled softmax (Eq. 35-36).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def text_quality_factor(
    sentiment_word_count: torch.Tensor,   # N_senti, [batch]
    total_token_count: torch.Tensor,       # N_total, [batch]
    emoji_intensities: list,               # list[batch] of python lists of s_j values
    theta_var: float = 0.5,
) -> torch.Tensor:
    """Q_T = N_senti / N_total + theta_var * Var(s_E)   (Eq. 32)."""
    density = sentiment_word_count.float() / total_token_count.float().clamp(min=1)

    variances = []
    for intensities in emoji_intensities:
        if len(intensities) < 2:
            variances.append(0.0)  # p < 2 -> Var(s_E) := 0
        else:
            variances.append(float(np.var(intensities)))
    var_tensor = torch.tensor(variances, device=sentiment_word_count.device, dtype=torch.float32)

    return density + theta_var * var_tensor


def laplacian_variance(image_np: np.ndarray) -> float:
    """No-reference blur metric: variance of the Laplacian edge response (Eq. 33's Var(nabla^2 I))."""
    if image_np.ndim == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_np
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def saliency_ratio(cls_attention: torch.Tensor, delta: float = 1.5) -> torch.Tensor:
    """
    Derivative-free saliency ratio rho_attn (Eq. 34), computed directly from the pre-trained
    ViT's final-layer [CLS]->patch attention map (averaged across heads), with NO backward pass.

    cls_attention: [batch, num_heads, v] raw attention of [CLS] to each of v local patches
                   (already softmax-normalized by the attention layer).
    delta: saliency threshold scaling factor (> 1).
    returns: rho_attn in [0, 1], the fraction of patches whose attention response exceeds
             delta * (uniform attention intensity).
    """
    avg_attn = cls_attention.mean(dim=1)  # average across heads -> [batch, v]
    v = avg_attn.size(-1)
    uniform_intensity = 1.0 / v  # spatially uniform attention baseline
    threshold = delta * uniform_intensity
    indicator = (avg_attn > threshold).float()
    return indicator.mean(dim=-1)  # [batch]


def image_quality_factor(
    cls_attention: torch.Tensor,     # [batch, num_heads, v]
    raw_images_np: list,              # list[batch] of HxWx3 uint8 numpy arrays
    delta: float = 1.5,
    gamma_blur: float = 0.05,
) -> torch.Tensor:
    """Q_I = rho_attn * exp(-gamma_blur / (Var(nabla^2 I) + eps))   (Eq. 33-34)."""
    rho = saliency_ratio(cls_attention, delta=delta)  # [batch]

    blur_vars = torch.tensor(
        [laplacian_variance(img) for img in raw_images_np],
        device=cls_attention.device,
        dtype=torch.float32,
    )
    clarity_penalty = torch.exp(-gamma_blur / (blur_vars + 1e-6))
    return rho * clarity_penalty


def cross_modal_weights(q_t: torch.Tensor, q_i: torch.Tensor, tau_q: float = 0.5):
    """Temperature-scaled softmax normalization into (w1, w2)  (Eq. 35-36)."""
    logits = torch.stack([q_t, q_i], dim=-1) / tau_q  # [batch, 2]
    weights = F.softmax(logits, dim=-1)
    w1, w2 = weights[:, 0], weights[:, 1]
    return w1, w2
