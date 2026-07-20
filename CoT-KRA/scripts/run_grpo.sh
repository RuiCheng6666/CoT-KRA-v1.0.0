#!/usr/bin/env bash
# Stage 2: alternating Phase A (downstream CE + L2) <-> Phase B (GRPO alignment).
# Expects a Stage-1 SFT checkpoint to already exist (see scripts/run_sft.sh).
set -e

export CUDA_VISIBLE_DEVICES=0,1

python -c "
import yaml, torch
from src.models.encoders import PolicyLLM, RobertaTextEncoder, ClipVisionEncoder
from src.models.cot_kra import CoTKRA
from src.training.alternating_loop import alternating_train
from src.data.dataset import TourismReviewDataset, collate_fn
from torch.utils.data import DataLoader

with open('configs/config.yaml') as f:
    cfg = yaml.safe_load(f)

device = 'cuda'
text_encoder = RobertaTextEncoder(cfg['models']['text_encoder'], device=device)
image_encoder = ClipVisionEncoder(cfg['models']['image_encoder'], device=device)

policy = PolicyLLM(model_name='outputs/sft_epoch4')  # path to your Stage-1 SFT checkpoint
cot_kra = CoTKRA(cfg, text_encoder, image_encoder).to(device)

train_ds = TourismReviewDataset(cfg['paths']['train_manifest'], cfg['paths']['image_root'])
train_loader = DataLoader(train_ds, batch_size=cfg['training']['downstream']['batch_size'],
                           shuffle=True, collate_fn=collate_fn)

def precompute_priors_fn(policy, batch):
    # Wire this to real LLM calls (build_text_cot_prompt / build_image_caption_prompt /
    # parse_emojis_with_llm from src/inference.py) for each sample in the batch.
    raise NotImplementedError('Fill in batched LLM prior generation for your data pipeline.')

alternating_train(policy, cot_kra, train_loader, precompute_priors_fn, cfg, device, num_cycles=3)
"
