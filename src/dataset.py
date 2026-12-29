"""Data pipeline (Member 1): index -> splits -> Dataset -> DataLoaders.

Shakl el data ba3d ma nefok el tar (https://zenodo.org/records/14039591):
    <data_root>/MPP20/<Organ>/<uuid>_<id>/ALL/<name> [d=..,x=..,y=..,w=..,h=..].jpg   -> sora
    <data_root>/MPP20/<Organ>/<uuid>_<id>/ALL/<name> [d=..,x=..,y=..,w=..,h=..].png   -> mask

el masks el asleya: 0 = mesh met3allem 3aleh, 1..7 = el classes.
ba3d el loader:     255 (ignore_index),       0..6 (nafs tarteeb configs/config.yaml).

men el repo root:
    python src/dataset.py --make-splits --data-root /content/data    # marra wahda bas, w ba3deen commit lel CSVs
    python src/dataset.py --check --data-root /content/data          # yegarrab batch men kol loader
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_LABELS = 8                                       # 0..7 fel masks el asleya
PX_COLS = [f"px_{i}" for i in range(RAW_LABELS)]     # 3adad el pixels le kol label
SPLIT_COLS = ["image", "mask", "organ", "slide"]     # el columns elly betet7afaz fel CSV

# nafs arqam ImageNet fe src/train.py w src/evaluate.py (lazem yefdalo zay ba3d)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def resolve_path(p):
    # law el path relative ben-kammelo men el repo root, law absolute bensebo zay ma howa
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------------------
# 1) Index: ben-gamma3 kol sora m3 el mask beta3etha
# --------------------------------------------------------------------------------------
def count_labels(mask_path):
    """ben7seb 3adad el pixels le kol label (0..7) fe mask wa7ed."""
    a = np.array(Image.open(mask_path))              # palette PNG: el arqam nafsaha hya el labels
    if a.ndim != 2:
        raise ValueError(f"{mask_path}: expected a single-channel mask, got shape {a.shape}")
    counts = np.bincount(a.ravel(), minlength=RAW_LABELS)
    # neta2aked en mafeesh ay pixel wa5ed label barra 0..7
    if len(counts) > RAW_LABELS:
        raise ValueError(f"{mask_path}: unexpected label {a.max()} (expected 0..{RAW_LABELS - 1})")
    return counts


def build_index(data_root, workers=8):
    """ben-raga3 DataFrame feeh saf le kol patch: image, mask, organ, slide, w px_0..px_7."""
    data_root = resolve_path(data_root)
    rows, missing = [], 0
    for img in sorted(data_root.rglob("*.jpg")):
        if img.name.startswith("._"):                # ben-skip files el mac el makhfeya
            continue
        mask = img.with_suffix(".png")
        if not mask.exists():
            missing += 1
            continue
        # ben-talla3 esm el slide wel organ men el folder path
        slide_dir = img.parent.parent if img.parent.name == "ALL" else img.parent
        rows.append({"image": img.relative_to(data_root).as_posix(),
                     "mask": mask.relative_to(data_root).as_posix(),
                     "organ": slide_dir.parent.name, "slide": slide_dir.name})
    if not rows:
        raise FileNotFoundError(f"No image/mask pairs found under {data_root}. Did you extract MPP20.tar there?")
    if missing:
        print(f"WARNING: {missing} images have no mask and were skipped")

    df = pd.DataFrame(rows)
    # ben-sta5dem multi-threading aashan ne3ed pixels el masks b sor3a
    with ThreadPoolExecutor(workers) as pool:
        counts = list(pool.map(count_labels, [data_root / m for m in df["mask"]]))
    df[PX_COLS] = np.stack(counts)
    return df


# --------------------------------------------------------------------------------------
# 2) Splits: ta2semet el data bel SLIDE aashan maye7salsh leakage
# --------------------------------------------------------------------------------------
def make_splits(df, val_frac=0.15, test_frac=0.15, seed=42, tries=500):
    """
    ben-2assem train/val/test bel SLIDE (mesh bel patch), 3ashan patches nafs el slide shabah ba3d
    w law et2asamo ben train w test el natayeg hateb2a a7san men el 7a2i2a (data leakage).

    kol organ beyet2esem lewahdo, w ben-garrab kaza ta2seema 3ashwa2eya w ne5tar elly nesab el classes
    feeha a2rab le 70/15/15 (el folds wel pen markings nadra, fa ta2seema wa7da momken tetla3 men gherhom).
    """
    df = df[df[PX_COLS[1:]].sum(axis=1) > 0]         # patch kollo unlabeled malosh lazma fel training
    per_slide = df.groupby(["organ", "slide"])[PX_COLS[1:]].sum()
    totals = per_slide.sum().to_numpy(dtype=float)
    seen = totals > 0                                # el classes elly mawgooda aslan fel data
    organs = {o: g.index.get_level_values("slide").to_numpy() for o, g in per_slide.groupby(level="organ")}
    px = {key: row.to_numpy(dtype=float) for key, row in per_slide.iterrows()}

    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    # ben-garrab `tries` ta2seema w ne7faz elly feeha a2al farq fe nesab el classes
    for _ in range(tries):
        assign = {}
        for organ, slides in organs.items():
            s = rng.permutation(slides)
            n_val, n_test = max(1, round(len(s) * val_frac)), max(1, round(len(s) * test_frac))
            if n_val + n_test >= len(s):
                raise ValueError(f"{organ}: only {len(s)} slides, not enough for three splits")
            for i, name in enumerate(s):
                assign[(organ, name)] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
        # ben-7seb el score: kol ma ya2rab men 0 kol ma tawzee3 el classes yeb2a azbat
        score = 0.0
        for split, frac in (("val", val_frac), ("test", test_frac)):
            got = sum(px[k] for k, v in assign.items() if v == split)
            score += np.abs(got[seen] / totals[seen] / frac - 1).sum()
        if score < best_score:
            best, best_score = assign, score

    which = pd.Series([best[k] for k in zip(df["organ"], df["slide"])], index=df.index)
    return {s: df[which == s].reset_index(drop=True) for s in ("train", "val", "test")}


def save_splits(splits, splits_dir):
    # ben-save train.csv, val.csv, test.csv fe folder splits_dir
    splits_dir = resolve_path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part[SPLIT_COLS].to_csv(splits_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} patches, {part['slide'].nunique()} slides -> {splits_dir / f'{name}.csv'}")


# --------------------------------------------------------------------------------------
# 3) Dataset: bey-load el sora wel mask w ye3melhom preprocessing
# --------------------------------------------------------------------------------------
class GrandQCDataset(Dataset):
    """
    bey-raga3 (image, mask): float (3, H, W) normalized, w long (H, W) feeh 0..6 aw 255.
    transform (optional): function betakhod (image, mask) numpy uint8 w bet-raga3hom -> le Member 3.
    """

    def __init__(self, csv_path, root, image_size=512, mask_offset=1, ignore_index=255, train=False, transform=None):
        self.df = pd.read_csv(csv_path)
        self.root, self.size = Path(root), image_size
        self.mask_offset, self.ignore_index = mask_offset, ignore_index
        self.train, self.transform = train, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.root / row["image"]).convert("RGB")
        msk = Image.open(self.root / row["mask"])
        # ben-resize el sora b BILINEAR, wel mask b NEAREST lazem aashan mayetla3sh labels mesh mawgooda
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if msk.size != (self.size, self.size):
            msk = msk.resize((self.size, self.size), Image.Resampling.NEAREST)
        img, msk = np.array(img), np.array(msk)

        # law fe custom augmentation (men Member 3) ben-taba2o hena aala el sora wel mask sawa
        if self.transform is not None:
            img, msk = self.transform(img, msk)

        # ben-hawel el sora le tensor (C, H, W) w ne3mel normalize b ImageNet stats
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        # ben-nazzel el labels men 1..7 le 0..6, wel 0 (mesh met3allem) beyet7awel le ignore_index (255)
        y = torch.from_numpy(np.ascontiguousarray(msk)).long() - self.mask_offset
        y[y < 0] = self.ignore_index

        # basic augmentation (flip + 90-degree rotation) law el training shghal men gheir transform kharegy
        if self.train and self.transform is None:    # el ansega malhash "fo2" w "ta7t", fa da aman
            if torch.rand(1) < 0.5: x, y = x.flip(-1), y.flip(-1)
            k = int(torch.randint(0, 4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        return x, y


# --------------------------------------------------------------------------------------
# 4) DataLoaders (src/train.py beynady el function di)
# --------------------------------------------------------------------------------------
def get_dataloaders(cfg, train_transform=None):
    """bey-raga3 (train_loader, val_loader, test_loader)."""
    d = cfg["data"]
    root, splits = resolve_path(d["root"]), resolve_path(d["splits_dir"])
    # neta2aked en files el splits mawgooda abl ma nebda
    for name in ("train", "val", "test"):
        if not (splits / f"{name}.csv").exists():
            raise FileNotFoundError(f"{splits / f'{name}.csv'} not found. Run: python src/dataset.py --make-splits")

    kw = dict(root=root, image_size=d["image_size"], mask_offset=d["mask_offset"], ignore_index=cfg["ignore_index"])
    train = GrandQCDataset(splits / "train.csv", train=True, transform=train_transform, **kw)
    val, test = GrandQCDataset(splits / "val.csv", **kw), GrandQCDataset(splits / "test.csv", **kw)

    lk = dict(batch_size=cfg["train"]["batch_size"], num_workers=d["num_workers"], pin_memory=torch.cuda.is_available())
    # train beyet3amaloh shuffle w drop_last, ama val/test la2 aashan el evaluation yeb2a sabet
    return (DataLoader(train, shuffle=True, drop_last=True, **lk), DataLoader(val, **lk), DataLoader(test, **lk))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="GrandQC data pipeline")
    p.add_argument("--data-root", default=None, help="override data.root")
    p.add_argument("--make-splits", action="store_true", help="write data/splits/{train,val,test}.csv")
    p.add_argument("--check", action="store_true", help="load one batch from every split")
    args = p.parse_args()

    # ben-e2ra el config men configs/config.yaml
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.data_root:
        config["data"]["root"] = args.data_root

    if args.make_splits:
        index = build_index(config["data"]["root"])
        save_splits(make_splits(index, seed=config["train"]["seed"]), config["data"]["splits_dir"])
    if args.check:
        # ben-test batch wa7ed men kol split w netba3 el shapes wel labels el mawgooda
        for name, loader in zip(("train", "val", "test"), get_dataloaders(config)):
            x, y = next(iter(loader))
            print(f"{name}: {tuple(x.shape)} {tuple(y.shape)} labels {torch.unique(y).tolist()}")
    if not (args.make_splits or args.check):
        p.print_help()