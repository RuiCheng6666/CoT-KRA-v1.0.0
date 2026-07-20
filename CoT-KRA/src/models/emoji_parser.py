"""
Dynamic, context-aware Emoji semantic reconstruction (Section III-C-2, Eq. 14-16).

Pipeline:
  1. An LLM (the policy model, prompted with the template in `src/prompts/templates.py`)
     parses each emoji e_j in context S into a triplet (d_j, s_j, lambda_j):
       d_j      -> free-text semantic description
       s_j in [0,1] -> emotional intensity
       lambda_j -> polarity label in {positive, neutral, negative}
  2. d_j is encoded by RoBERTa + mean-pooled + projected into the unified space (Eq. 15).
  3. A *learnable* polarity-modulation projection family {W_pos, W_neu, W_neg} (instead of a
     hard-coded constant sign flip) transforms each emoji vector into its polarity subspace,
     weighted by intensity s_j, and averaged across all p emojis in the review (Eq. 16).
  4. A piecewise defense returns a zero vector when p == 0 (no emojis), preventing div-by-zero.
"""
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

POLARITY_LABELS = ["positive", "neutral", "negative"]


@dataclass
class EmojiAttribute:
    emoji: str
    description: str      # d_j
    intensity: float       # s_j in [0, 1]
    polarity: str          # lambda_j in {positive, neutral, negative}


class PolarityModulationProjection(nn.Module):
    """The learnable matrix family {W_lambda} in Eq. (16), replacing constant sign-flip."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.ModuleDict(
            {label: nn.Linear(d_model, d_model, bias=False) for label in POLARITY_LABELS}
        )
        for m in self.proj.values():
            nn.init.xavier_uniform_(m.weight)

    def forward(self, vec: torch.Tensor, polarity: str) -> torch.Tensor:
        return self.proj[polarity](vec)


class DynamicEmojiEncoder(nn.Module):
    """Reconstructs the discrete emoji attribute metadata into a continuous H_E vector (Eq. 14-16)."""

    def __init__(self, d_model: int, text_encoder, align_proj: nn.Linear):
        """
        text_encoder: a callable(list[str]) -> [batch, d_enc] pooled sentence embeddings
                      (e.g. RoBERTa mean-pooled), used to encode d_j.
        align_proj: the SAME W_S, b_S linear layer used for text alignment (Eq. 15 reuses it).
        """
        super().__init__()
        self.text_encoder = text_encoder
        self.align_proj = align_proj
        self.polarity_proj = PolarityModulationProjection(d_model)
        self.d_model = d_model

    def forward(self, batch_attrs: List[List[EmojiAttribute]], device) -> torch.Tensor:
        """
        batch_attrs: list (len=batch) of lists of EmojiAttribute for that sample.
        returns H_E: [batch, d_model]
        """
        batch_size = len(batch_attrs)
        out = torch.zeros(batch_size, self.d_model, device=device)

        # Flatten to encode all descriptions in a single encoder call for efficiency.
        flat_descs, owner_idx, meta = [], [], []
        for i, attrs in enumerate(batch_attrs):
            for a in attrs:
                flat_descs.append(a.description)
                owner_idx.append(i)
                meta.append(a)

        if len(flat_descs) == 0:
            # Piecewise defense: no emojis in the whole batch -> zero vectors (Eq. 16, p=0 case)
            return out

        pooled = self.text_encoder(flat_descs)         # [num_emojis, d_enc]
        vecs = self.align_proj(pooled)                   # e_j in R^d, Eq. (15)

        # Accumulate per-sample weighted, polarity-projected emoji vectors.
        sums = torch.zeros(batch_size, self.d_model, device=device)
        weight_sums = torch.zeros(batch_size, device=device)

        for k, (i, a) in enumerate(zip(owner_idx, meta)):
            projected = self.polarity_proj(vecs[k], a.polarity)  # W_{lambda_j}(e_j)
            sums[i] += a.intensity * projected                     # weighted by s_j
            weight_sums[i] += a.intensity

        for i in range(batch_size):
            if len(batch_attrs[i]) == 0:
                continue  # stays zero (piecewise defense)
            denom = weight_sums[i] if weight_sums[i] > 1e-8 else 1.0
            out[i] = sums[i] / denom

        return out
