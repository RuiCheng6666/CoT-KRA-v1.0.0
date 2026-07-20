"""
Temperature-regulated bidirectional cross-modal self-attention (Section III-E-2, Eq. 37-44).

Key design point stressed by the paper: the quality-confidence gate (w1 or w2) is applied
OUTSIDE the softmax, not folded into the dot-product logits. If it were inside softmax, a
near-zero-confidence source modality would push logits toward a degenerate uniform
distribution and the model would absorb noise uniformly. Keeping the gate outside truncates
low-quality contributions multiplicatively after attention weights are already well-formed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossModalAttention(nn.Module):
    """One directional stream: `query_stream` attends to `kv_stream`, gated by the confidence
    weight of the KV (source) modality."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        return x.view(b, seq, self.n_heads, self.d_head).transpose(1, 2)  # [b, h, seq, d_head]

    def forward(
        self,
        query_stream: torch.Tensor,   # [batch, n_q, d]  e.g. X_S (condition-enhanced text)
        kv_stream: torch.Tensor,       # [batch, n_kv, d]  e.g. X_I (condition-enhanced image)
        source_confidence: torch.Tensor,  # [batch] the OTHER modality's quality weight (w2 for text-dominant, w1 for image-dominant)
    ) -> torch.Tensor:
        """Eq. (37)-(40) for text-dominant stream; Eq. (41)-(44) for image-dominant stream
        (same module, arguments swapped)."""
        Q = self._shape(self.q_proj(query_stream))
        K = self._shape(self.k_proj(kv_stream))
        V = self._shape(self.v_proj(kv_stream))

        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_head)
        attn = F.softmax(scores, dim=-1)  # softmax computed WITHOUT the confidence gate
        attn = self.dropout(attn)

        context = torch.matmul(attn, V)  # [b, h, n_q, d_head]
        context = context.transpose(1, 2).contiguous().view(
            query_stream.size(0), query_stream.size(1), self.d_model
        )
        context = self.out_proj(context)

        # Confidence gate applied OUTSIDE softmax, multiplicatively, then residual-added.
        gate = source_confidence.view(-1, 1, 1)  # broadcast over seq & feature dims
        gated_context = gate * context

        return query_stream + gated_context  # residual connection, Eq. (40)/(44)


class BidirectionalCrossModalFusion(nn.Module):
    """Runs both directions: text-dominant (image assists) and image-dominant (text assists)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.text_dominant = GatedCrossModalAttention(d_model, n_heads, dropout)
        self.image_dominant = GatedCrossModalAttention(d_model, n_heads, dropout)

    def forward(self, x_text: torch.Tensor, x_image: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        """
        x_text:  [batch, n, d]  condition-enhanced text features (X_S)
        x_image: [batch, v, d]  condition-enhanced image features (X_I)
        w1: text quality weight, w2: image quality weight (from quality_gate.cross_modal_weights)
        """
        h_text = self.text_dominant(x_text, x_image, source_confidence=w2)   # Eq. (40)
        h_image = self.image_dominant(x_image, x_text, source_confidence=w1)  # Eq. (44)
        return h_text, h_image
