"""
Thin wrappers around pretrained RoBERTa (text), CLIP-ViT-B/32 (image), and the LLaMA-3-8B-Instruct
policy model (generation + LoRA), matching Section III-D-1 and IV-A.
"""
from typing import List

import torch
import torch.nn as nn
from transformers import (
    RobertaModel,
    RobertaTokenizerFast,
    CLIPVisionModel,
    CLIPImageProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model


class RobertaTextEncoder(nn.Module):
    """RoBERTa-base text encoder, d_enc = 768 (Eq. 17)."""

    def __init__(self, model_name: str = "roberta-base", max_len: int = 128, device="cuda"):
        super().__init__()
        self.tokenizer = RobertaTokenizerFast.from_pretrained(model_name)
        self.model = RobertaModel.from_pretrained(model_name)
        self.max_len = max_len
        self.device = device
        self.model.to(device)

    def encode_sequence(self, texts: List[str]):
        """Returns full hidden states + attention mask for CLN/attention modules.
        H_S: [batch, seq, d_enc]"""
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
        ).to(self.device)
        out = self.model(**enc)
        return out.last_hidden_state, enc["attention_mask"]

    def encode_pooled(self, texts: List[str]) -> torch.Tensor:
        """Mean-pooled sentence embedding, used for c_T / c_I condition vectors and emoji
        description encoding (Eq. 15, 21-22)."""
        if len(texts) == 0:
            return torch.zeros(0, self.model.config.hidden_size, device=self.device)
        hidden, mask = self.encode_sequence(texts)
        mask_f = mask.unsqueeze(-1).float()
        summed = (hidden * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1e-6)
        return summed / counts


class ClipVisionEncoder(nn.Module):
    """CLIP-ViT-B/32 image encoder, d_vis = 512, v = 50 patches (1 CLS + 49 patches) (Eq. 18)."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device="cuda"):
        super().__init__()
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.device = device
        self.model.to(device)

    def encode(self, pil_images: List):
        """Returns patch features + last-layer [CLS]->patch attention map for derivative-free
        saliency computation (Eq. 34)."""
        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
        out = self.model(**inputs, output_attentions=True)
        patch_features = out.last_hidden_state  # [batch, v=50, d_vis]
        last_layer_attn = out.attentions[-1]      # [batch, heads, v, v]
        cls_to_patch_attn = last_layer_attn[:, :, 0, 1:]  # [CLS] row, drop self-attn to CLS -> [batch, heads, v-1]
        return patch_features, cls_to_patch_attn


class PolicyLLM(nn.Module):
    """The generative policy backbone (Meta-Llama-3-8B-Instruct) with a LoRA bypass
    (Eq. 52-53), used for both SFT (Stage 1) and GRPO (Stage 2)."""

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        device_map="auto",
        torch_dtype=torch.bfloat16,
    ):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device_map, torch_dtype=torch_dtype
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, lora_cfg)  # Eq. (52)-(53): freeze W0, train A,B

    def generate(self, prompts: List[str], num_return_sequences: int = 1, temperature: float = 0.7,
                 max_new_tokens: int = 256):
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        out = self.model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        decoded = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return decoded
