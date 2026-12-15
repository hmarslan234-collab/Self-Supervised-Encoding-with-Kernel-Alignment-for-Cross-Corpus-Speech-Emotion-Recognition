# Cross-Corpus Speech Emotion Recognition via Frozen WavLM Layer Routing & Kernel Alignment

Official PyTorch implementation for the IEEE conference paper:
**"Layer-Selective Adaptation of Frozen Self-Supervised Speech Encoders with Kernel Distribution Alignment for Cross-Corpus Speech Emotion Recognition"**

## Overview
- **Frozen Backbone:** Extracts intermediate paralinguistic representations (layers 4–9) from `WavLM-Base+` without updating the 94.7M encoder parameters.
- **Gated Paralinguistic Layer Router (GPLR):** Dynamically weights intermediate Transformer layers per utterance.
- **Attentive Statistics Pooling (ASP):** Computes attention-weighted temporal mean and standard deviation descriptors projected to a 256-D embedding space.
- **Domain Alignment:** Supports multi-kernel `Global-MMD` and entropy-regularized `Subdomain LMMD` across `CREMA-D`, `RAVDESS`, and German `EMO-DB`.

## Quick Start
```bash
pip install -r requirements.txt
python train_eval.py --epochs 35 --batch_size 32 --lr 1e-3 --seed 42
```
