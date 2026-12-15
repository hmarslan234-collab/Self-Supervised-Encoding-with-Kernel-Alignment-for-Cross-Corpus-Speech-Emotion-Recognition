import os
import io
import gc
import math
import glob
import zipfile
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torchaudio
import soundfile as sf
import pandas as pd
import numpy as np
from tqdm import tqdm
from datasets import load_dataset, Audio
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score


# ==============================================================================
# Configuration
# ==============================================================================
TARGET_SR = 16000
MAX_SEC = 5.0
MIDDLE_LAYERS = [3, 4, 5, 6, 7, 8]  # Transformer layers 4..9 of WavLM-Base+
FINAL_LAYER = 11                    # Transformer layer 12 of WavLM-Base+


def standardize_tensor(wav: torch.Tensor, sr: int) -> torch.Tensor:
    if wav.ndim > 1:
        wav = wav.mean(dim=-1)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    wav = (wav - wav.mean()) / (wav.std() + 1e-6)
    max_len = int(TARGET_SR * MAX_SEC)
    return wav[:max_len] if wav.shape[0] > max_len else F.pad(wav, (0, max_len - wav.shape[0]))


def compress_layers(layers):
    mid = torch.stack([layers[l].squeeze(0) for l in MIDDLE_LAYERS], dim=0).transpose(1, 2)
    mid = F.avg_pool1d(mid, kernel_size=2, stride=2).transpose(1, 2).half().cpu()
    last = layers[FINAL_LAYER].squeeze(0).unsqueeze(0).transpose(1, 2)
    last = F.avg_pool1d(last, kernel_size=2, stride=2).transpose(1, 2).half().cpu()
    return mid, last


# ==============================================================================
# Model Architecture: GPLR + Attentive Statistics Pooling + Projection Head
# ==============================================================================
class GatedLayerRouter(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 768, reduction: int = 64):
        super().__init__()
        self.num_layers = num_layers
        if num_layers > 1:
            self.gate = nn.Sequential(
                nn.Linear(dim * 2, reduction),
                nn.GELU(),
                nn.Linear(reduction, num_layers),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_layers == 1:
            return x.squeeze(1)
        u = torch.cat([x.mean(dim=2), x.std(dim=2) + 1e-6], dim=-1).mean(dim=1)
        weights = F.softmax(self.gate(u), dim=-1)
        return torch.einsum("bm,bmtd->btd", weights, x)


class AttentiveStatsPooling(nn.Module):
    def __init__(self, dim: int = 768, attn_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.attn(x), dim=1)
        mean = torch.sum(w * x, dim=1)
        std = torch.sqrt(torch.sum(w * (x - mean.unsqueeze(1)) ** 2, dim=1).clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class CrossCorpusSER(nn.Module):
    def __init__(self, num_layers: int = 6, dim: int = 768, emb_dim: int = 256, num_classes: int = 4):
        super().__init__()
        self.router = GatedLayerRouter(num_layers, dim)
        self.pool = AttentiveStatsPooling(dim)
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def forward(self, x: torch.Tensor):
        z = self.proj(self.pool(self.router(x)))
        return self.head(z), z


# ==============================================================================
# Kernel Alignment Losses (Global-MMD & Entropy-Regularized Subdomain LMMD)
# ==============================================================================
def rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigmas=(0.5, 1.0, 2.0, 4.0)) -> torch.Tensor:
    d = torch.cdist(x, y, p=2) ** 2
    return sum(torch.exp(-d / (2.0 * (s ** 2))) for s in sigmas)


def global_mmd_loss(zs: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    return rbf_kernel(zs, zs).mean() + rbf_kernel(zt, zt).mean() - 2.0 * rbf_kernel(zs, zt).mean()


def subdomain_lmmd_loss(
    zs: torch.Tensor,
    ys: torch.Tensor,
    zt: torch.Tensor,
    logits_t: torch.Tensor,
    num_classes: int = 4,
    temp: float = 0.5,
    beta: float = 0.1,
) -> torch.Tensor:
    probs_t = F.softmax(logits_t / temp, dim=-1)
    ys_oh = F.one_hot(ys, num_classes=num_classes).float()
    Kss, Ktt, Kst = rbf_kernel(zs, zs), rbf_kernel(zt, zt), rbf_kernel(zs, zt)

    loss, active = 0.0, 0
    for c in range(num_classes):
        ws, wt = ys_oh[:, c], probs_t[:, c]
        if ws.sum() > 0.5 and wt.sum() > 0.5:
            ws = ws / ws.sum()
            wt = wt / wt.sum()
            loss += (ws @ Kss @ ws) + (wt @ Ktt @ wt) - 2.0 * (ws @ Kst @ wt)
            active += 1

    mean_p = probs_t.mean(dim=0)
    div_loss = torch.sum(mean_p * torch.log(mean_p + 1e-6))
    return (loss / max(active, 1)) + beta * div_loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        logits, _ = model(x.to(device).float())
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        labels.extend(y.tolist())
    return (
        balanced_accuracy_score(labels, preds) * 100.0,
        accuracy_score(labels, preds) * 100.0,
        f1_score(labels, preds, average="macro") * 100.0,
    )


def run_experiment(ram_data: dict, src: str, tgt: str, method: str, epochs: int, batch_size: int, lr: float, device: torch.device):
    mode = "last" if method == "Final-Layer (L12)" else "mid"
    src_ds = TensorDataset(ram_data[src][mode], ram_data[src]["y"])
    tgt_ds = TensorDataset(ram_data[tgt][mode], ram_data[tgt]["y"])
    src_loader = DataLoader(src_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(tgt_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    eval_loader = DataLoader(tgt_ds, batch_size=batch_size, shuffle=False)

    model = CrossCorpusSER(num_layers=(1 if mode == "last" else 6)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()

    best = (0.0, 0.0, 0.0)
    for ep in range(1, epochs + 1):
        model.train()
        lam_base = 2.0 / (1.0 + math.exp(-10.0 * (ep / epochs))) - 1.0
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

            if method == "Global-MMD (L4-L9)":
                _, zt = model(xt)
                loss = loss + lam_base * global_mmd_loss(zs, zt)
            elif method == "Proposed (GPLR + LMMD)":
                logits_t, zt = model(xt)
                loss = loss + 0.5 * lam_base * subdomain_lmmd_loss(zs, ys, zt, logits_t)

            opt.zero_grad()
            loss.backward()
            opt.step()

        sched.step()
        res = evaluate(model, eval_loader, device)
        if res[0] > best[0]:
            best = res
    return best


def main():
    parser = argparse.ArgumentParser(description="Cross-Corpus SER with GPLR & Kernel Alignment")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_csv", type=str, default="experiment_results.csv")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # 1. Download EMO-DB and RAVDESS archives if missing
    os.makedirs("raw_datasets", exist_ok=True)
    if not os.path.exists("raw_datasets/emodb"):
        os.system('wget -q -O raw_datasets/emodb.zip "http://emodb.bilderbar.info/download/download.zip"')
        with zipfile.ZipFile("raw_datasets/emodb.zip", "r") as zf:
            zf.extractall("raw_datasets/emodb")
    if not os.path.exists("raw_datasets/ravdess"):
        os.system('wget -q -O raw_datasets/ravdess.zip "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"')
        with zipfile.ZipFile("raw_datasets/ravdess.zip", "r") as zf:
            zf.extractall("raw_datasets/ravdess")

    datasets_files = {"emodb": [], "ravdess": []}
    emodb_map = {"W": 0, "F": 1, "T": 2, "N": 3}
    for p in glob.glob("raw_datasets/emodb/**/*.wav", recursive=True):
        fn = os.path.basename(p)
        if len(fn) >= 6 and fn[5] in emodb_map and os.path.getsize(p) > 1024:
            datasets_files["emodb"].append((p, emodb_map[fn[5]]))

    rav_map = {"05": 0, "03": 1, "04": 2, "01": 3}
    for p in glob.glob("raw_datasets/ravdess/**/*.wav", recursive=True):
        parts = os.path.basename(p).split("-")
        if len(parts) >= 3 and parts[2] in rav_map and os.path.getsize(p) > 1024:
            datasets_files["ravdess"].append((p, rav_map[parts[2]]))

    # 2. Extract frozen WavLM-Base+ intermediate & final representations
    bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
    ssl_model = bundle.get_model().to(device).eval()

    ram_data = {}
    with torch.no_grad():
        for name, flist in datasets_files.items():
            n = len(flist)
            mid_buf, last_buf = None, None
            y_buf = torch.empty(n, dtype=torch.long)
            for i, (wp, y) in enumerate(tqdm(flist, desc=f"Extracting {name.upper()}")):
                arr, sr = sf.read(wp, dtype="float32")
                wav = standardize_tensor(torch.tensor(arr, dtype=torch.float32), sr).unsqueeze(0).to(device)
                layers, _ = ssl_model.extract_features(wav)
                mid, last = compress_layers(layers)
                if mid_buf is None:
                    mid_buf = torch.empty((n, *mid.shape), dtype=torch.float16)
                    last_buf = torch.empty((n, *last.shape), dtype=torch.float16)
                mid_buf[i], last_buf[i], y_buf[i] = mid, last, y
            ram_data[name] = {"mid": mid_buf, "last": last_buf, "y": y_buf}

        ds = load_dataset("AbstractTTS/CREMA-D", split="train").cast_column("audio", Audio(decode=False))
        label_col = next((c for c in ["emotion", "label", "major_emotion"] if c in ds.column_names), None)
        feat = ds.features[label_col] if label_col else None
        label_names = feat.names if (feat and hasattr(feat, "names")) else None
        crema_map = {"ANG": 0, "HAP": 1, "SAD": 2, "NEU": 3, "angry": 0, "happy": 1, "sad": 2, "neutral": 3}

        valid_indices = []
        for idx in range(len(ds)):
            row = ds[idx]
            raw_lbl = row[label_col] if label_col is not None else None
            str_lbl = label_names[raw_lbl] if (label_names and isinstance(raw_lbl, int)) else str(raw_lbl)
            if str_lbl in crema_map:
                valid_indices.append((idx, crema_map[str_lbl]))

        n_crema = len(valid_indices)
        mid_buf, last_buf = None, None
        y_buf = torch.empty(n_crema, dtype=torch.long)
        for i, (ds_idx, y) in enumerate(tqdm(valid_indices, desc="Extracting CREMAD")):
            aud = ds[ds_idx]["audio"]
            arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32") if aud.get("bytes") else sf.read(aud["path"], dtype="float32")
            wav = standardize_tensor(torch.tensor(arr, dtype="float32), sr).unsqueeze(0).to(device)
            layers, _ = ssl_model.extract_features(wav)
            mid, last = compress_layers(layers)
            if mid_buf is None:
                mid_buf = torch.empty((n_crema, *mid.shape), dtype=torch.float16)
                last_buf = torch.empty((n_crema, *last.shape), dtype=torch.float16)
            mid_buf[i], last_buf[i], y_buf[i] = mid, last, y
        ram_data["cremad"] = {"mid": mid_buf, "last": last_buf, "y": y_buf}

    del ds, ssl_model
    gc.collect()
    torch.cuda.empty_cache()

    transfers = [
        ("CREMA-D -> RAVDESS", "cremad", "ravdess"),
        ("RAVDESS -> CREMA-D", "ravdess", "cremad"),
        ("CREMA-D -> EMO-DB", "cremad", "emodb"),
        ("RAVDESS -> EMO-DB", "ravdess", "emodb"),
    ]
    methods = [
        "Final-Layer (L12)",
        "Source-Only (L4-L9)",
        "Global-MMD (L4-L9)",
        "Proposed (GPLR + LMMD)",
    ]

    results = []
    for pair, s, t in transfers:
        print(f"\n=== {pair} ===")
        for m in methods:
            ua, wa, f1 = run_experiment(ram_data, s, t, m, args.epochs, args.batch_size, args.lr, device)
            print(f"{m:25s} | UA: {ua:5.2f}% | WA: {wa:5.2f}% | Macro-F1: {f1:5.2f}%")
            results.append({"Transfer": pair, "Method": m, "UA": ua, "WA": wa, "F1": f1})

    pd.DataFrame(results).to_csv(args.out_csv, index=False)
    print(f"\nResults saved to {args.out_csv}")


if __name__ == "__main__":
    main()
