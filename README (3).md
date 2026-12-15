# Cross-Corpus Speech Emotion Recognition with Frozen WavLM Layer Routing and Kernel Alignment

Code for the IEEE conference paper
**"Layer-Selective Self-Supervised Encoding with Kernel Alignment for Cross-Corpus Speech Emotion Recognition"**.

## Overview
- **Frozen backbone:** WavLM-Base+ (torchaudio `WAVLM_BASE_PLUS`) is never updated; Transformer layers 4–9 are used, and layer 12 only for the baseline.
- **Gated Paralinguistic Layer Router (GPLR):** predicts utterance-specific weights over layers 4–9.
- **Attentive statistics pooling (ASP):** attention-weighted mean and standard deviation, projected to a 256-D embedding.
- **Domain alignment:** multi-kernel Global-MMD, or class-conditional LMMD with soft pseudo-labels (T = 0.5) and a marginal entropy term (beta = 0.1).
- **Corpora:** CREMA-D, RAVDESS and EMO-DB, mapped to angry / happy / sad / neutral.
- About 0.59 M trainable parameters.

## Methods run by the script
| Name | What it is |
|---|---|
| `Final-Layer (L12)` | L12 features, no router, no alignment |
| `Mean-Pool (L4-L9)` | uniform average of L4–L9 (ablation that isolates GPLR) |
| `Source-Only (L4-L9)` | GPLR, no alignment |
| `Global-MMD (L4-L9)` | GPLR + Global-MMD, lambda_max = 1.0 |
| `Hard-LMMD (L4-L9)` | GPLR + LMMD with a 0.7 confidence threshold, lambda_max = 1.0 (ablation) |
| `Soft-LMMD (L4-L9)` | GPLR + soft LMMD + entropy term, lambda_max = 0.5 (paper's LMMD) |

## Quick start (Colab with Google Drive)
```python
from google.colab import drive; drive.mount('/content/drive')
!pip install -r requirements.txt
!python train_eval.py --work_dir /content/drive/MyDrive/cc_ser --seeds 42 43 44
```
Everything is written to `--work_dir` while it runs, so a disconnect loses nothing: rerun the same command and finished runs are skipped.

## Outputs
- `features/*.pt` – cached WavLM features (extracted once).
- `results.csv` – one row per (task, method, seed) with **last-epoch** scores (`*_last`, no target labels used) and **best-epoch** scores (`*_oracle`, epoch picked with target labels; report only as an upper bound), plus the mean GPLR layer weights on the target corpus.
- `epoch_log.csv` – target UA / WA / macro-F1 after every epoch.
- `summary.csv` – mean and standard deviation over seeds.
