"""
Cross-corpus SER with a frozen WavLM-Base+ encoder, a Gated Paralinguistic Layer
Router (GPLR) over layers 4-9, attentive statistics pooling and kernel alignment.

Changes from v1
  * fixed the SyntaxError in the CREMA-D extraction loop (dtype="float32)).
  * features are cached to disk (one .pt per corpus), so a Colab disconnect does
    not force a new extraction.
  * every finished (task, method, seed) row is appended to the results CSV at
    once, and finished rows are skipped on restart (resumable).
  * per-epoch target metrics are logged to a second CSV.
  * two scores are reported per run:
      - "last":   the model after the final epoch (no target labels used at all);
      - "oracle": the best epoch by target UA (uses target labels for selection,
                  so it is an upper bound and must be labelled as such).
  * extra methods for the paper's ablations:
      - "Mean-Pool (L4-L9)": uniform average of L4-L9, no GPLR (isolates GPLR);
      - "Hard-LMMD (L4-L9)": confidence-threshold LMMD (tau = 0.7, lambda_max = 1).
  * mean GPLR routing weights on the target corpus are saved for each run.

Colab usage (Google Drive keeps everything across disconnects):
    from google.colab import drive; drive.mount('/content/drive')
    !python train_eval.py --work_dir /content/drive/MyDrive/cc_ser --seeds 42 43 44
"""
import os
import io
import gc
import csv
import math
import glob
import random
import zipfile
import argparse
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

# ==============================================================================
# Configuration
# ==============================================================================
TARGET_SR = 16000
MAX_SEC = 5.0
MIDDLE_LAYERS = [3, 4, 5, 6, 7, 8]  # Transformer layers 4..9 of WavLM-Base+
FINAL_LAYER = 11                    # Transformer layer 12 of WavLM-Base+
CLASSES = ["angry", "happy", "sad", "neutral"]

METHODS = [
    "Final-Layer (L12)",
    "Mean-Pool (L4-L9)",
    "Source-Only (L4-L9)",
    "Global-MMD (L4-L9)",
    "Hard-LMMD (L4-L9)",
    "Soft-LMMD (L4-L9)",
]
TRANSFERS = [
    ("CREMA-D -> RAVDESS", "cremad", "ravdess"),
    ("RAVDESS -> CREMA-D", "ravdess", "cremad"),
    ("CREMA-D -> EMO-DB", "cremad", "emodb"),
    ("RAVDESS -> EMO-DB", "ravdess", "emodb"),
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def standardize_tensor(wav: torch.Tensor, sr: int) -> torch.Tensor:
    if wav.ndim > 1:
        wav = wav.mean(dim=-1)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    wav = (wav - wav.mean()) / (wav.std() + 1e-6)
    max_len = int(TARGET_SR * MAX_SEC)
    return wav[:max_len] if wav.shape[0] > max_len else F.pad(wav, (0, max_len - wav.shape[0]))


def compress_layers(layers):
    """Stack L4-L9 and L12, halve the frame rate (avg-pool, k=2) and store in fp16."""
    mid = torch.stack([layers[l].squeeze(0) for l in MIDDLE_LAYERS], dim=0).transpose(1, 2)
    mid = F.avg_pool1d(mid, kernel_size=2, stride=2).transpose(1, 2).half().cpu()
    last = layers[FINAL_LAYER].squeeze(0).unsqueeze(0).transpose(1, 2)
    last = F.avg_pool1d(last, kernel_size=2, stride=2).transpose(1, 2).half().cpu()
    return mid, last


# ==============================================================================
# Model: GPLR + Attentive Statistics Pooling + Projection Head
# ==============================================================================
class GatedLayerRouter(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 768, reduction: int = 64, mode: str = "gate"):
        super().__init__()
        self.num_layers, self.mode = num_layers, mode
        self.last_weights = None
        if num_layers > 1 and mode == "gate":
            self.gate = nn.Sequential(nn.Linear(dim * 2, reduction), nn.GELU(), nn.Linear(reduction, num_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, M, T, D]
        if self.num_layers == 1:
            return x.squeeze(1)
        if self.mode == "mean":
            return x.mean(dim=1)
        u = torch.cat([x.mean(dim=2), x.std(dim=2) + 1e-6], dim=-1).mean(dim=1)
        weights = F.softmax(self.gate(u), dim=-1)
        self.last_weights = weights.detach()
        return torch.einsum("bm,bmtd->btd", weights, x)


class AttentiveStatsPooling(nn.Module):
    def __init__(self, dim: int = 768, attn_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.attn(x), dim=1)
        mean = torch.sum(w * x, dim=1)
        std = torch.sqrt(torch.sum(w * (x - mean.unsqueeze(1)) ** 2, dim=1).clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class CrossCorpusSER(nn.Module):
    def __init__(self, num_layers=6, dim=768, emb_dim=256, num_classes=4, router_mode="gate"):
        super().__init__()
        self.router = GatedLayerRouter(num_layers, dim, mode=router_mode)
        self.pool = AttentiveStatsPooling(dim)
        self.proj = nn.Sequential(nn.Linear(dim * 2, emb_dim), nn.BatchNorm1d(emb_dim), nn.GELU(), nn.Dropout(0.3))
        self.head = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        z = self.proj(self.pool(self.router(x)))
        return self.head(z), z


# ==============================================================================
# Kernel alignment losses
# ==============================================================================
def rbf_kernel(x, y, sigmas=(0.5, 1.0, 2.0, 4.0)):
    d = torch.cdist(x, y, p=2) ** 2
    return sum(torch.exp(-d / (2.0 * (s ** 2))) for s in sigmas)


def global_mmd_loss(zs, zt):
    return rbf_kernel(zs, zs).mean() + rbf_kernel(zt, zt).mean() - 2.0 * rbf_kernel(zs, zt).mean()


def _class_mmd(Kss, Ktt, Kst, ys_oh, wt_all, num_classes, min_mass):
    loss, active = 0.0, 0
    for c in range(num_classes):
        ws, wt = ys_oh[:, c], wt_all[:, c]
        if ws.sum() > 0.5 and wt.sum() > min_mass:
            ws, wt = ws / ws.sum(), wt / wt.sum()
            loss = loss + (ws @ Kss @ ws) + (wt @ Ktt @ wt) - 2.0 * (ws @ Kst @ wt)
            active += 1
    return loss / max(active, 1), active


def soft_lmmd_loss(zs, ys, zt, logits_t, num_classes=4, temp=0.5, beta=0.1):
    """Temperature-sharpened soft pseudo-labels + batch marginal-entropy term."""
    probs_t = F.softmax(logits_t / temp, dim=-1)
    ys_oh = F.one_hot(ys, num_classes=num_classes).float()
    loss, _ = _class_mmd(rbf_kernel(zs, zs), rbf_kernel(zt, zt), rbf_kernel(zs, zt), ys_oh, probs_t, num_classes, 0.5)
    mean_p = probs_t.mean(dim=0)
    return loss + beta * torch.sum(mean_p * torch.log(mean_p + 1e-6))


def hard_lmmd_loss(zs, ys, zt, logits_t, num_classes=4, conf_thresh=0.7):
    """Ablation: target samples below the confidence threshold get zero weight."""
    probs_t = F.softmax(logits_t, dim=-1)
    gated = probs_t * (probs_t.max(dim=-1)[0] >= conf_thresh).float().unsqueeze(1)
    ys_oh = F.one_hot(ys, num_classes=num_classes).float()
    loss, _ = _class_mmd(rbf_kernel(zs, zs), rbf_kernel(zt, zt), rbf_kernel(zs, zt), ys_oh, gated, num_classes, 1e-4)
    return loss


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels, wts = [], [], []
    for x, y in loader:
        logits, _ = model(x.to(device).float())
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        labels.extend(y.tolist())
        if model.router.last_weights is not None:
            wts.append(model.router.last_weights.cpu())
    mean_w = torch.cat(wts).mean(0).tolist() if wts else []
    return (balanced_accuracy_score(labels, preds) * 100.0,
            accuracy_score(labels, preds) * 100.0,
            f1_score(labels, preds, average="macro") * 100.0), mean_w


def run_experiment(ram_data, src, tgt, method, epochs, batch_size, lr, seed, device, epoch_log):
    set_seed(seed)
    mode = "last" if method.startswith("Final-Layer") else "mid"
    src_ds = TensorDataset(ram_data[src][mode], ram_data[src]["y"])
    tgt_ds = TensorDataset(ram_data[tgt][mode], ram_data[tgt]["y"])
    g = torch.Generator().manual_seed(seed)
    src_loader = DataLoader(src_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
    tgt_loader = DataLoader(tgt_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
    eval_loader = DataLoader(tgt_ds, batch_size=batch_size, shuffle=False)

    model = CrossCorpusSER(num_layers=(1 if mode == "last" else 6),
                           router_mode=("mean" if method.startswith("Mean-Pool") else "gate")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()

    best, last, last_w = (0.0, 0.0, 0.0), None, []
    for ep in range(1, epochs + 1):
        model.train()
        ramp = 2.0 / (1.0 + math.exp(-10.0 * (ep / epochs))) - 1.0
        tgt_iter = iter(tgt_loader)
        for xs, ys in src_loader:
            try:
                xt, _ = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader)
                xt, _ = next(tgt_iter)
            xs, ys, xt = xs.to(device).float(), ys.to(device), xt.to(device).float()
            logits_s, zs = model(xs)
            loss = ce(logits_s, ys)
            if method.startswith("Global-MMD"):
                _, zt = model(xt)
                loss = loss + 1.0 * ramp * global_mmd_loss(zs, zt)
            elif method.startswith("Hard-LMMD"):
                logits_t, zt = model(xt)
                loss = loss + 1.0 * ramp * hard_lmmd_loss(zs, ys, zt, logits_t)
            elif method.startswith("Soft-LMMD"):
                logits_t, zt = model(xt)
                loss = loss + 0.5 * ramp * soft_lmmd_loss(zs, ys, zt, logits_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        res, last_w = evaluate(model, eval_loader, device)
        last = res
        if res[0] > best[0]:
            best = res
        epoch_log([src, tgt, method, seed, ep, *[round(v, 4) for v in res]])
    return last, best, last_w


# ==============================================================================
# Data
# ==============================================================================
def download(url, dst):
    if not os.path.exists(dst):
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dst)


def list_files(raw_dir):
    files = {"emodb": [], "ravdess": []}
    emodb_map = {"W": 0, "F": 1, "T": 2, "N": 3}
    for p in glob.glob(f"{raw_dir}/emodb/**/*.wav", recursive=True):
        fn = os.path.basename(p)
        if len(fn) >= 6 and fn[5] in emodb_map and os.path.getsize(p) > 1024:
            files["emodb"].append((p, emodb_map[fn[5]]))
    rav_map = {"05": 0, "03": 1, "04": 2, "01": 3}
    for p in glob.glob(f"{raw_dir}/ravdess/**/*.wav", recursive=True):
        parts = os.path.basename(p).split("-")
        if len(parts) >= 3 and parts[2] in rav_map and os.path.getsize(p) > 1024:
            files["ravdess"].append((p, rav_map[parts[2]]))
    return files


def extract_corpus(name, items, read_fn, ssl_model, device):
    n = len(items)
    mid_buf, last_buf = None, None
    y_buf = torch.empty(n, dtype=torch.long)
    for i, (key, y) in enumerate(tqdm(items, desc=f"Extracting {name.upper()}")):
        arr, sr = read_fn(key)
        wav = standardize_tensor(torch.tensor(arr, dtype=torch.float32), sr).unsqueeze(0).to(device)
        layers, _ = ssl_model.extract_features(wav)
        mid, last = compress_layers(layers)
        if mid_buf is None:
            mid_buf = torch.empty((n, *mid.shape), dtype=torch.float16)
            last_buf = torch.empty((n, *last.shape), dtype=torch.float16)
        mid_buf[i], last_buf[i], y_buf[i] = mid, last, y
    return {"mid": mid_buf, "last": last_buf, "y": y_buf}


def load_features(work_dir, device):
    raw_dir, feat_dir = f"{work_dir}/raw_datasets", f"{work_dir}/features"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)
    names = ["emodb", "ravdess", "cremad"]
    if all(os.path.exists(f"{feat_dir}/{n}.pt") for n in names):
        print("Loading cached features")
        return {n: torch.load(f"{feat_dir}/{n}.pt") for n in names}

    for name, url in [("emodb", "http://emodb.bilderbar.info/download/download.zip"),
                      ("ravdess", "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content")]:
        if not os.path.exists(f"{raw_dir}/{name}"):
            download(url, f"{raw_dir}/{name}.zip")
            with zipfile.ZipFile(f"{raw_dir}/{name}.zip") as zf:
                zf.extractall(f"{raw_dir}/{name}")

    ssl_model = torchaudio.pipelines.WAVLM_BASE_PLUS.get_model().to(device).eval()
    files = list_files(raw_dir)
    ram = {}
    with torch.no_grad():
        for name in ["emodb", "ravdess"]:
            path = f"{feat_dir}/{name}.pt"
            if os.path.exists(path):
                ram[name] = torch.load(path)
            else:
                ram[name] = extract_corpus(name, files[name], lambda p: sf.read(p, dtype="float32"), ssl_model, device)
                torch.save(ram[name], path)
            print(f"{name}: {len(ram[name]['y'])} utterances, class counts {torch.bincount(ram[name]['y']).tolist()}")

        path = f"{feat_dir}/cremad.pt"
        if os.path.exists(path):
            ram["cremad"] = torch.load(path)
        else:
            from datasets import load_dataset, Audio
            ds = load_dataset("AbstractTTS/CREMA-D", split="train").cast_column("audio", Audio(decode=False))
            label_col = next((c for c in ["emotion", "label", "major_emotion"] if c in ds.column_names), None)
            feat = ds.features[label_col] if label_col else None
            label_names = feat.names if (feat is not None and hasattr(feat, "names")) else None
            crema_map = {"ANG": 0, "HAP": 1, "SAD": 2, "NEU": 3, "angry": 0, "happy": 1, "sad": 2, "neutral": 3}
            items = []
            for idx in range(len(ds)):
                raw = ds[idx][label_col] if label_col else None
                lbl = label_names[raw] if (label_names and isinstance(raw, int)) else str(raw)
                if lbl in crema_map:
                    items.append((idx, crema_map[lbl]))

            def read_crema(idx):
                aud = ds[idx]["audio"]
                src = io.BytesIO(aud["bytes"]) if aud.get("bytes") else aud["path"]
                return sf.read(src, dtype="float32")

            ram["cremad"] = extract_corpus("cremad", items, read_crema, ssl_model, device)
            torch.save(ram["cremad"], path)
            del ds
        print(f"cremad: {len(ram['cremad']['y'])} utterances, class counts {torch.bincount(ram['cremad']['y']).tolist()}")

    del ssl_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ram


# ==============================================================================
# Main
# ==============================================================================
def append_row(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser(description="Cross-corpus SER with GPLR and kernel alignment")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--work_dir", type=str, default=".")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    os.makedirs(args.work_dir, exist_ok=True)
    res_csv = f"{args.work_dir}/results.csv"
    ep_csv = f"{args.work_dir}/epoch_log.csv"

    done = set()
    if os.path.exists(res_csv):
        df = pd.read_csv(res_csv)
        done = set(zip(df["Transfer"], df["Method"], df["Seed"]))
        print(f"Resuming: {len(done)} runs already finished")

    ram = load_features(args.work_dir, device)
    ep_header = ["Source", "Target", "Method", "Seed", "Epoch", "UA", "WA", "F1"]
    res_header = ["Transfer", "Method", "Seed",
                  "UA_last", "WA_last", "F1_last", "UA_oracle", "WA_oracle", "F1_oracle", "GPLR_weights_target"]

    for seed in args.seeds:
        for pair, s, t in TRANSFERS:
            for m in args.methods:
                if (pair, m, seed) in done:
                    continue
                last, best, w = run_experiment(ram, s, t, m, args.epochs, args.batch_size, args.lr, seed, device,
                                               lambda row: append_row(ep_csv, ep_header, row))
                print(f"seed {seed} | {pair:20s} | {m:22s} | last UA {last[0]:5.2f} | oracle UA {best[0]:5.2f}")
                append_row(res_csv, res_header,
                           [pair, m, seed, *[round(v, 2) for v in last], *[round(v, 2) for v in best],
                            " ".join(f"{x:.3f}" for x in w)])

    df = pd.read_csv(res_csv)
    summary = df.groupby(["Transfer", "Method"])[["UA_last", "F1_last", "UA_oracle", "F1_oracle"]].agg(["mean", "std"])
    summary.to_csv(f"{args.work_dir}/summary.csv")
    print(summary.round(2))


if __name__ == "__main__":
    main()
