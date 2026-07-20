"""
Conditional Layer Normalization (CLN) collaborative feature encoding.

Implements Eq. (21)-(31): pooled condition vectors from the LLM-generated
CoT text (c_T) / image captions (c_I) drive dynamic scale (sigmoid-gated)
and shift (unconstrained) parameters applied row-wise after a multi-head
self-attention + residual block on the raw RoBERTa / CLIP features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    hidden: [batch, seq, d]
    mask:   [batch, seq] with 1 for valid tokens, 0 for padding. If None, uses all tokens.
    returns: [batch, d]
    """
    if mask is None:
        return hidden.mean(dim=1)
    mask = mask.unsqueeze(-1).to(hidden.dtype)  # [batch, seq, 1]
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


class ConditionalLayerNorm(nn.Module):
    """Given a residual feature matrix X and a condition vector c, produce gamma(c), beta(c)
    and apply them row-wise: y_i = gamma_i * LayerNorm(x_i) + beta_i  (Eq. 25-31)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.ln = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)
        self.gamma_proj = nn.Linear(d_model, d_model)  # Eq. (25)
        self.beta_proj = nn.Linear(d_model, d_model)   # Eq. (26)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, seq, d]  residual feature matrix (after self-attn + residual)
        condition: [batch, d] pooled condition vector (c_T or c_I)
        """
        gamma = torch.sigmoid(self.gamma_proj(condition))  # Eq. (27), gate in (0,1)
        beta = self.beta_proj(condition)                    # Eq. (28), unconstrained shift

        normed = self.ln(x)  # row-level layer norm
        gamma = gamma.unsqueeze(1)  # [batch, 1, d] broadcast over sequence
        beta = beta.unsqueeze(1)
        return gamma * normed + beta  # Eq. (29)/(31)


class CLNBlock(nn.Module):
    """Multi-head self-attention + residual -> Conditional LayerNorm, for one modality stream
    (Eq. 23-31). Shared implementation for both text (TC condition) and image (IC condition)
    branches."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.cln = ConditionalLayerNorm(d_model, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        x: [batch, seq, d]        raw aligned modality features (H_S or H_I after projection)
        condition: [batch, d]      pooled CoT / caption condition vector (c_T or c_I)
        key_padding_mask: [batch, seq] True where PAD (per nn.MultiheadAttention convention)
        """
        attn_out, _ = self.self_attn(
            x, x, x, key_padding_mask=key_padding_mask, need_weights=False
        )  # Eq. (23)-(24)
        residual = x + self.dropout(attn_out)
        return self.cln(residual, condition)  # Eq. (29)/(31)
