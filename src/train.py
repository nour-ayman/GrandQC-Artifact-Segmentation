#!/usr/bin/env python
"""Shared training & validation engine (Member 2).

Everyone (Member 3 / 4 included) trains through this file. What is trained is chosen in
configs/config.yaml:

    train.model : unet | deeplab | segformer
    train.loss  : ce | whatever Member 3's src/losses.py:build_loss(cfg) understands

Run from the repo root:

    python src/train.py --dry-run                 # fake data, 2 epochs, checks the whole pipeline
    python src/train.py                           # real training
    python src/train.py --resume                  # continue after a Colab disconnect
    python src/train.py --check-masks             # print the label values found in the real masks
    python src/train.py --save-dir /content/drive/MyDrive/GrandQC/checkpoints   # keep ckpts on Drive

Extension contract for the other members
----------------------------------------
* src/models/deeplab.py / src/models/segformer.py must expose  build_model(cfg) -> nn.Module
  (input (B,3,H,W), output logits (B,num_classes,H,W)); read your own section from cfg["model"][...].
* src/losses.py must expose  build_loss(cfg) -> callable(logits, target) -> scalar loss
  (use cfg["ignore_index"]).
* src/dataset.py (Member 1) must expose  get_dataloaders(cfg)  returning (train_loader, val_loader, ...).
  If it is missing or fails to import, a fallback CSV loader is used and a WARNING is printed.
"""
import argparse
import importlib
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]          # repo root
if str(ROOT) not in sys.path:                       # lets `python src/train.py` find `src.*`
    sys.path.insert(0, str(ROOT))

from src.models.unet import UNet  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
RESAMPLE = getattr(Image, "Resampling", Image)      # Pillow >= 9.1 moved the constants
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def warn(msg):
    print(f"\n⚠️  WARNING: {msg}\n", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def resolve_path(p):
    """Relative paths in the config are relative to the repo root; absolute paths (Drive) are kept."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data", "train", "model", "num_classes", "class_names", "ignore_index"):
        if key not in cfg:
            raise KeyError(f"'{key}' is missing from {path}")
    if len(cfg["class_names"]) != cfg["num_classes"]:
        raise ValueError(f"num_classes={cfg['num_classes']} but {len(cfg['class_names'])} class_names")
    cfg["data"].setdefault("mask_offset", 0)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Model / loss factories
# --------------------------------------------------------------------------------------
def build_model(cfg):
    name = cfg["train"]["model"].lower()
    num_classes = cfg["num_classes"]
    if name == "unet":
        return UNet(num_classes=num_classes, **cfg["model"].get("unet", {}))
    if name in ("deeplab", "segformer"):
        module_name = f"src.models.{name}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name == module_name:
                raise NotImplementedError(
                    f"train.model='{name}' but {module_name.replace('.', '/')}.py does not exist yet.") from e
            raise
        if not hasattr(module, "build_model"):
            raise AttributeError(f"{module_name} must expose build_model(cfg) -> nn.Module")
        return module.build_model(cfg)
    raise ValueError(f"Unknown train.model '{name}' (expected unet | deeplab | segformer)")


def build_loss(cfg):
    name = cfg["train"]["loss"].lower()
    try:
        from src.losses import build_loss as _build_loss   # Member 3's version
    except ImportError as e:
        if name != "ce":
            raise RuntimeError(f"train.loss='{name}' needs src/losses.py:build_loss (Member 3), "
                               f"but importing it failed: {e!r}") from e
        warn(f"could not import build_loss from src/losses.py ({e!r}). "
             "Falling back to plain CrossEntropyLoss because train.loss='ce'.")
        return nn.CrossEntropyLoss(ignore_index=cfg["ignore_index"])
    return _build_loss(cfg)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_mask(path, size, mask_offset, ignore_index):
    """Read a mask as an (H, W) int64 array of class ids (0..num_classes-1, or ignore_index)."""
    m = Image.open(path).resize((size, size), RESAMPLE.NEAREST)   # palette ("P") masks keep their indices
    a = np.array(m)
    if a.ndim == 3:                                  # RGB / RGBA / LA mask
        ch = a[..., :3] if a.shape[2] >= 3 else a[..., :1]
        if not all((ch[..., 0] == ch[..., k]).all() for k in range(1, ch.shape[2])):
            raise ValueError(f"{path} is a colour-coded RGB mask (channels differ). "
                             "A colour -> class-id mapping is needed; ask Member 1.")
        a = ch[..., 0]                               # grey-looking RGB: all channels identical
    a = a.astype(np.int64)
    if mask_offset:
        valid = a != ignore_index
        a = np.where(valid, a - mask_offset, a)
        a[valid & (a < 0)] = ignore_index            # e.g. raw 0 = "no label" when masks are 1..7
    return a


class SegDataset(Dataset):
    """Fallback loader. CSV with columns `image`, `mask` (paths relative to `root`)."""

    def __init__(self, csv_path, root, image_size, mask_offset=0, ignore_index=255, train=False):
        self.df = pd.read_csv(csv_path)
        self.root, self.size, self.train = root, image_size, train
        self.mask_offset, self.ignore_index = mask_offset, ignore_index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, row["image"])).convert("RGB").resize((self.size, self.size), RESAMPLE.BILINEAR)
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        msk = torch.from_numpy(load_mask(os.path.join(self.root, row["mask"]), self.size,
                                         self.mask_offset, self.ignore_index)).long()
        if self.train:  # simple safe augmentation: flips
            if random.random() < 0.5: img, msk = img.flip(-1), msk.flip(-1)
            if random.random() < 0.5: img, msk = img.flip(-2), msk.flip(-2)
        return img, msk


def fake_loaders(cfg):
    n, s = 16, 128
    y = torch.randint(0, cfg["num_classes"], (n, s, s))
    y[:, :4, :4] = cfg["ignore_index"]               # exercise the ignore path too
    ds = torch.utils.data.TensorDataset(torch.randn(n, 3, s, s), y)
    bs = cfg["train"]["batch_size"]
    return DataLoader(ds, batch_size=bs, shuffle=True), DataLoader(ds, batch_size=bs)


def get_loaders(cfg, dry_run, data_root):
    if dry_run:
        return fake_loaders(cfg)
    try:
        from src.dataset import get_dataloaders        # Member 1's version
        cfg["data"]["root"] = data_root                # so --data-root (e.g. Drive) reaches Member 1's loader too
        transform = None
        if cfg["train"].get("augment", "basic") != "basic":
            from src.augmentations import build_transform  # Member 3
            transform = build_transform(cfg)
        loaders = get_dataloaders(cfg, train_transform=transform)
        print("Using Member 1's src/dataset.py")
        return loaders[0], loaders[1]
    except ImportError as e:
        if isinstance(e, ModuleNotFoundError) and e.name == "src.dataset":
            reason = "src/dataset.py was not found (Member 1 has not merged it yet)"
        else:
            reason = f"src/dataset.py exists but failed to import: {e!r}  <-- this is a bug in dataset.py"
        warn(f"{reason}.\n   Using the FALLBACK CSV loader in train.py (flip augmentation only).")
    d = cfg["data"]
    splits = resolve_path(d["splits_dir"])
    for name in ("train.csv", "val.csv"):
        if not (splits / name).exists():
            raise FileNotFoundError(f"{splits / name} not found (splits are made by Member 1)")
    kw = dict(root=data_root, image_size=d["image_size"], mask_offset=d["mask_offset"],
              ignore_index=cfg["ignore_index"])
    tr = SegDataset(splits / "train.csv", train=True, **kw)
    va = SegDataset(splits / "val.csv", **kw)
    bs, nw, pin = cfg["train"]["batch_size"], d["num_workers"], torch.cuda.is_available()
    return (DataLoader(tr, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin),
            DataLoader(va, batch_size=bs, num_workers=nw, pin_memory=pin))


def check_label_range(msks, cfg, where):
    """Fail early with a readable message instead of a cryptic CUDA device-side assert."""
    n, ign = cfg["num_classes"], cfg["ignore_index"]
    vals = torch.unique(msks).tolist()
    bad = [v for v in vals if v != ign and not 0 <= v < n]
    if bad:
        raise ValueError(
            f"[{where}] mask values {vals} are outside 0..{n - 1} (+ ignore_index={ign}); bad: {bad}.\n"
            f"  If the raw masks are 1..{n}, set data.mask_offset: 1 in configs/config.yaml.\n"
            f"  Run `python src/train.py --check-masks` to see the real values.")


def check_masks(cfg, data_root, n_samples=50, split="train"):
    """Print which raw label values the mask files contain (run this once on the real dataset).
    Uses the split CSV if it exists; otherwise searches data_root for mask files directly."""
    csv = resolve_path(cfg["data"]["splits_dir"]) / f"{split}.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        rels = df["mask"].sample(min(n_samples, len(df)), random_state=0).tolist()
        source = csv.name
    else:
        found = [p for p in Path(data_root).rglob("*mask*")      # adjust the pattern to GrandQC's mask file names
                 if p.suffix.lower() in (".png", ".tif", ".tiff")]
        if not found:
            raise FileNotFoundError(f"{csv} does not exist and no '*mask*' files were found under {data_root}. "
                                    "Adjust the glob pattern in check_masks to match the mask file names.")
        random.Random(0).shuffle(found)
        rels = [str(p.relative_to(data_root)) for p in found[:n_samples]]
        source = f"glob under {data_root} ({len(found)} mask files found, no {csv.name} yet)"

    values, modes, shapes, colour = Counter(), Counter(), Counter(), 0
    for rel in rels:
        im = Image.open(os.path.join(data_root, rel))
        modes[im.mode] += 1
        a = np.array(im)
        shapes[a.shape] += 1
        if a.ndim == 3:
            ch = a[..., :3] if a.shape[2] >= 3 else a[..., :1]
            if not all((ch[..., 0] == ch[..., k]).all() for k in range(1, ch.shape[2])):
                colour += 1
            a = ch[..., 0]
        u, c = np.unique(a, return_counts=True)
        values.update(dict(zip(u.tolist(), c.tolist())))
    n, ign = cfg["num_classes"], cfg["ignore_index"]
    print(f"Checked {len(rels)} masks from {source}")
    print(f"  PIL modes : {dict(modes)}   (L/P = single channel, RGB = 3 channels)")
    print(f"  shapes    : {dict(shapes)}")
    print(f"  values    : {sorted(values)}")
    total = sum(values.values())
    for v in sorted(values):
        print(f"     {v:>3}: {100 * values[v] / total:6.2f}% of pixels")
    found_vals = set(values) - {ign}
    if colour:
        print(f"  ✗ {colour} masks are colour-coded RGB (channels differ): a colour->class mapping is required.")
    elif found_vals <= set(range(n)):
        print(f"  ✓ values are within 0..{n - 1}: keep data.mask_offset: 0")
    elif found_vals <= set(range(1, n + 1)):
        print(f"  ✗ values are 1..{n}: set data.mask_offset: 1 in configs/config.yaml")
    elif found_vals <= set(range(n + 1)):
        print(f"  ✗ values are 0..{n} ({n + 1} distinct values for {n} classes): most likely 1..{n} are the classes and "
              f"0 means 'no label'.\n    Set data.mask_offset: 1 (raw 0 then becomes ignore_index). Confirm with Member 1.")
    else:
        print(f"  ✗ unexpected values {sorted(found_vals - set(range(n)))}: talk to Member 1 before training")

# --------------------------------------------------------------------------------------
# Metrics, train / validation loops
# --------------------------------------------------------------------------------------
class SegMetrics:
    """Confusion-matrix metrics accumulated over a whole epoch."""

    def __init__(self, n, ignore):
        self.n, self.ignore = n, ignore
        self.cm = torch.zeros(n, n, dtype=torch.long)

    def update(self, logits, target):
        pred = logits.argmax(1).flatten().cpu()
        target = target.flatten().cpu()
        keep = target != self.ignore
        pred, target = pred[keep], target[keep]
        if target.numel() and (target.min() < 0 or target.max() >= self.n):
            raise ValueError(f"target values {torch.unique(target).tolist()} outside 0..{self.n - 1}; "
                             "check data.mask_offset (python src/train.py --check-masks)")
        self.cm += torch.bincount(target * self.n + pred, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        cm = self.cm.float(); tp = cm.diag(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn).clamp(min=1)
        dice = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
        present = cm.sum(1) > 0
        iou_pc = iou.clone(); iou_pc[~present] = float("nan")   # class mesh mawgooda fel GT = "n/a" mesh 0
        return {"pixel_acc": (tp.sum() / cm.sum().clamp(min=1)).item(),
                "miou": iou[present].mean().item(), "mdice": dice[present].mean().item(),
                "iou_per_class": iou_pc.tolist()}


def train_one_epoch(model, loader, criterion, optimizer, scaler, use_amp, log_every, device):
    model.train(); total, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device).long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        total += loss.item() * x.size(0); count += x.size(0)
        if (i + 1) % log_every == 0:
            print(f"   batch {i + 1}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total / max(count, 1)


@torch.no_grad()
def validate(model, loader, criterion, use_amp, cfg, device):
    model.eval(); metrics = SegMetrics(cfg["num_classes"], cfg["ignore_index"]); total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device).long()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x); loss = criterion(logits, y)
        total += loss.item() * x.size(0); count += x.size(0)
        metrics.update(logits.float(), y)
    out = metrics.compute(); out["loss"] = total / max(count, 1)
    return out


# --------------------------------------------------------------------------------------
# Checkpoints / plots
# --------------------------------------------------------------------------------------
def save_ckpt(path, state):
    """Write atomically: a Colab disconnect in the middle of a save must not corrupt the file."""
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # old torch without weights_only
        return torch.load(path, map_location=device)


def pick_examples(loader, cfg, min_area=0.05):
    """Bey5tar patch wa7da le kol artifact class (law akhadna awel batch bas, ghaleban kollo Normal Tissue)."""
    from src.evaluate import ARTIFACT_CLASS_IDS
    found, first = {}, None
    for x, y in loader:
        first = first or (x[0], y[0])
        for c in ARTIFACT_CLASS_IDS:
            area = (y == c).float().mean((1, 2))
            if c not in found and area.max() >= min_area:
                found[c] = (x[area.argmax()], y[area.argmax()])
        if len(found) == len(ARTIFACT_CLASS_IDS):
            break
    chosen = [found[c] for c in sorted(found)] or [first]
    return torch.stack([c[0] for c in chosen]), torch.stack([c[1] for c in chosen])


def save_plots(hist, best_iou_pc, cfg, model, val_loader, device, prefix, dry_run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tag = " [DRY RUN - fake data]" if dry_run else ""

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train"); ax[0].plot(hist["epoch"], hist["val_loss"], label="val")
    ax[0].set_title("Loss" + tag); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["val_miou"], label="mIoU"); ax[1].plot(hist["epoch"], hist["val_mdice"], label="mDice")
    ax[1].set_title("Validation metrics" + tag); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{prefix}_curves.png", dpi=120); plt.close()

    if best_iou_pc is not None:
        plt.figure(figsize=(9, 4))
        bars = plt.bar(cfg["class_names"], np.nan_to_num(best_iou_pc))
        plt.bar_label(bars, labels=["n/a" if v != v else f"{v:.2f}" for v in best_iou_pc]); plt.ylim(0, 1.05)
        plt.xticks(rotation=45, ha="right"); plt.ylabel("IoU"); plt.title("Per-class IoU (best epoch, validation)" + tag)
        plt.tight_layout(); plt.savefig(f"{prefix}_iou.png", dpi=120); plt.close()

    # visual check: image / ground truth / prediction (best weights are already loaded in `model`)
    from src.evaluate import mask_to_color
    model.eval()
    x, y = pick_examples(val_loader, cfg)
    with torch.no_grad():
        pred = torch.cat([model(xi[None].to(device)).argmax(1).cpu() for xi in x])
    fig, ax = plt.subplots(len(x), 3, figsize=(10, 3.3 * len(x)), squeeze=False)
    for i in range(len(x)):
        img = x[i] * IMAGENET_STD + IMAGENET_MEAN
        ax[i, 0].imshow(img.permute(1, 2, 0).clamp(0, 1)); ax[i, 0].set_title("Image")
        ax[i, 1].imshow(mask_to_color(y[i].numpy())); ax[i, 1].set_title("Ground truth (black = unlabeled)")
        ax[i, 2].imshow(mask_to_color(pred[i].numpy())); ax[i, 2].set_title("Prediction" + tag)
        for a in ax[i]: a.axis("off")
    ids = [c for c in range(cfg["num_classes"]) if (y == c).any() or (pred == c).any()]
    handles = [plt.Rectangle((0, 0), 1, 1, color=mask_to_color(np.array([[c]]))[0, 0] / 255.0) for c in ids]
    fig.legend(handles, [cfg["class_names"][c] for c in ids], loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.12 / len(x), 1, 1]); plt.savefig(f"{prefix}_preds.png", dpi=120); plt.close()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def train(cfg, dry_run=False, resume=None, save_dir=None, data_root=None):
    t = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    set_seed(t["seed"])

    run_name = f"{t['model']}_{t['loss']}"
    if t.get("augment", "basic") != "basic":
        run_name += f"_{t['augment']}"
    if dry_run:
        run_name = f"DRYRUN_{run_name}"
        print("=" * 72)
        print(" DRY RUN: fake random data, 2 epochs. The numbers below are MEANINGLESS.")
        print(f" Files are saved as '{run_name}_*' so they cannot be mistaken for real training.")
        print("=" * 72)
        if resume:
            print(" (resume is ignored in a dry run)"); resume = None
    epochs = 2 if dry_run else t["epochs"]
    use_amp = bool(t["use_amp"]) and device.type == "cuda"

    out_dir = resolve_path(save_dir or t["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / f"{run_name}_best.pth", out_dir / f"{run_name}_last.pth"
    log_path, prefix = out_dir / f"{run_name}_log.csv", str(out_dir / run_name)
    print(f"Run: {run_name} | save_dir: {out_dir} | AMP: {use_amp}")

    data_root = str(resolve_path(data_root or cfg["data"]["root"]))
    train_loader, val_loader = get_loaders(cfg, dry_run, data_root)
    for name, loader in (("train", train_loader), ("val", val_loader)):
        imgs, msks = next(iter(loader))
        check_label_range(msks, cfg, name)
        print(f"{name} batch: {tuple(imgs.shape)} {tuple(msks.shape)} | mask values: {torch.unique(msks).tolist()[:12]}")

    model = build_model(cfg).to(device)
    print(f"Model: {t['model']} | Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    criterion = build_loss(cfg)
    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)
    lr = (cfg["model"].get(t["model"]) or {}).get("lr", t["lr"])      # model.<name>.lr (law mawgood) bey8alleb train.lr
    print(f"Loss: {t['loss']} | augment: {t.get('augment', 'basic')} | lr: {lr}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_miou, bad, best_iou_pc, start_epoch = [], -1.0, 0, None, 1
    if resume:
        src = Path(resume) if resume != "auto" else last_path
        if src.exists():
            ck = load_ckpt(src, device)
            model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
            history, best_miou, bad = ck["history"], ck["best_miou"], ck["bad"]
            best_iou_pc, start_epoch = ck["best_iou_pc"], ck["epoch"] + 1
            print(f"Resumed from {src} (finished epoch {ck['epoch']}, best mIoU {best_miou:.4f})")
        else:
            print(f"--resume given but {src} does not exist: starting from scratch")

    patience = t["early_stop_patience"]
    if patience and bad >= patience:
        print("Early stopping had already triggered in the resumed run: nothing left to train.")
        start_epoch = epochs + 1

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        print(f"Epoch {epoch}/{epochs}", flush=True)
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, use_amp, t["log_every"], device)
        val = validate(model, val_loader, criterion, use_amp, cfg, device)
        scheduler.step()
        secs = time.time() - start
        print(f" train_loss {tr_loss:.4f} | val_loss {val['loss']:.4f} | mIoU {val['miou']:.4f} | "
              f"mDice {val['mdice']:.4f} | acc {val['pixel_acc']:.4f} | {secs:.0f}s")
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val["loss"], "val_miou": val["miou"],
                        "val_mdice": val["mdice"], "val_pixel_acc": val["pixel_acc"], "time_s": secs})
        pd.DataFrame(history).to_csv(log_path, index=False)

        improved = val["miou"] > best_miou
        if improved:
            best_miou, bad, best_iou_pc = val["miou"], 0, val["iou_per_class"]
            save_ckpt(best_path, {"model": model.state_dict(), "epoch": epoch, "miou": best_miou,
                                  "iou_per_class": best_iou_pc, "config": cfg, "dry_run": dry_run})
            print(f" saved best model (mIoU {best_miou:.4f}) -> {best_path.name}")
            print("   IoU: " + " | ".join(f"{n} {v:.3f}" for n, v in zip(cfg["class_names"], best_iou_pc) if v == v))
        else:
            bad += 1
        # full training state, overwritten every epoch: this is what --resume continues from
        save_ckpt(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                              "epoch": epoch, "best_miou": best_miou, "bad": bad, "best_iou_pc": best_iou_pc,
                              "history": history, "config": cfg, "dry_run": dry_run})
        if not improved and patience and bad >= patience:
            print(" early stopping"); break

    if not history:
        print("No history to report."); return
    hist = pd.DataFrame(history)
    if best_path.exists():                       # plots / predictions use the BEST weights
        model.load_state_dict(load_ckpt(best_path, device)["model"])
    save_plots(hist, best_iou_pc, cfg, model, val_loader, device, prefix, dry_run)
    print(f"Done. Best val mIoU: {best_miou:.4f} | checkpoint: {best_path} | plots: {prefix}_*.png")
    if dry_run:
        print("(DRY RUN finished - this was fake data, do NOT report these numbers.)")


def parse_args():
    p = argparse.ArgumentParser(description="Train / validate a segmentation model (config: configs/config.yaml)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to config.yaml")
    p.add_argument("--dry-run", action="store_true", help="fake data, 2 epochs, DRYRUN_* checkpoint names")
    p.add_argument("--resume", nargs="?", const="auto", default=None, metavar="CKPT",
                   help="continue from <save_dir>/<model>_<loss>_last.pth (or from CKPT if given)")
    p.add_argument("--save-dir", default=None, help="override train.save_dir (e.g. a Google Drive folder)")
    p.add_argument("--data-root", default=None, help="override data.root")
    p.add_argument("--check-masks", nargs="?", const=50, type=int, default=None, metavar="N",
                   help="print the label values of N (default 50) training masks and exit")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    if args.check_masks is not None:
        check_masks(config, str(resolve_path(args.data_root or config["data"]["root"])), args.check_masks)
    else:
        train(config, dry_run=args.dry_run, resume=args.resume, save_dir=args.save_dir, data_root=args.data_root)
