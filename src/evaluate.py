import csv
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Benzawed el root folder fe sys.path aashan ne2dar ne3mel import men src.* (law el file etshaghal lewa7do)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG_PATH = ROOT / "configs" / "config.yaml"


# --------------------------------------------------------------------------------------
# El classes betetakhed men configs/config.yaml (el shared contract) — mesh mktooba hena
# --------------------------------------------------------------------------------------
# nos5a ehtyateya law el config mesh mawgood (nafs tarteeb config.yaml belzabt)
_FALLBACK_CLASS_NAMES = [
    "Normal Tissue",
    "Fold",
    "Darkspot & Foreign Object",
    "Pen Marking",
    "Edge & Air Bubble",
    "Out of Focus",
    "Background",
]

# el classes elly MESH artifacts (ma tet7sebsh fel QC artifact % wala fel foreground mIoU)
NON_ARTIFACT_NAMES = {"normal tissue", "background"}

# alwan sabta le kol class (bel esm) aashan el masks teban wadeha
_COLOR_BY_NAME = {
    "normal tissue": [200, 200, 200],               # romady fate7
    "fold": [230, 25, 75],                          # a7mar
    "darkspot & foreign object": [145, 30, 180],    # banafsegy
    "pen marking": [0, 130, 200],                   # azra2
    "edge & air bubble": [60, 180, 75],             # a5dar
    "out of focus": [245, 130, 48],                 # borto2aly
    "background": [30, 30, 30],                     # romady ghame2
}
# alwan ehtyateya law fe class esmaha mesh fel list elly fo2
_FALLBACK_PALETTE = [
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
]


def _load_shared_config() -> dict:
    try:
        import yaml
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (OSError, ImportError) as e:
        warnings.warn(f"Could not read {CONFIG_PATH} ({e!r}); using the fallback class list.")
        return {}


_CFG = _load_shared_config()

DEFAULT_CLASS_NAMES: List[str] = list(_CFG.get("class_names", _FALLBACK_CLASS_NAMES))
NUM_CLASSES: int = len(DEFAULT_CLASS_NAMES)
IGNORE_INDEX: int = int(_CFG.get("ignore_index", 255))
IMAGE_SIZE: int = int(_CFG.get("data", {}).get("image_size", 512))

NON_ARTIFACT_CLASS_IDS: List[int] = [
    i for i, n in enumerate(DEFAULT_CLASS_NAMES) if n.strip().lower() in NON_ARTIFACT_NAMES
]
ARTIFACT_CLASS_IDS: List[int] = [i for i in range(NUM_CLASSES) if i not in NON_ARTIFACT_CLASS_IDS]

DEFAULT_CLASS_COLORS = np.array(
    [
        _COLOR_BY_NAME.get(n.strip().lower(), _FALLBACK_PALETTE[i % len(_FALLBACK_PALETTE)])
        for i, n in enumerate(DEFAULT_CLASS_NAMES)
    ],
    dtype=np.uint8,
)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def compute_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: Optional[int] = IGNORE_INDEX,
) -> np.ndarray:
    """
    benhseb el confusion matrix b-shape (num_classes, num_classes):
    el rows = ground truth, el cols = predicted
    """
    # benfok el tensors le 1D w nehawelhom le int64 (law el mask uint8, targets * num_classes kan hay-overflow)
    preds = preds.detach().cpu().reshape(-1).long()
    targets = targets.detach().cpu().reshape(-1).long()

    # law fe class ID 3ayzeen netgahlo (masalan 255) bensheelo
    if ignore_index is not None:
        valid = targets != ignore_index
        preds = preds[valid]
        targets = targets[valid]

    # badal ma nemsa7 el values el ghalat fel sekket, bentala3 error wad7 (ghaleban moshkelet mask_offset)
    bad_t = (targets < 0) | (targets >= num_classes)
    if bad_t.any():
        raise ValueError(
            f"target values {sorted(torch.unique(targets[bad_t]).tolist())} are outside 0..{num_classes - 1} "
            f"(ignore_index={ignore_index}). Check data.mask_offset in configs/config.yaml "
            f"(python src/train.py --check-masks)."
        )
    bad_p = (preds < 0) | (preds >= num_classes)
    if bad_p.any():
        raise ValueError(f"prediction values {sorted(torch.unique(preds[bad_p]).tolist())} are outside 0..{num_classes - 1}")

    # benhawel kol (target, pred) le index wa7ed w ne3eddo b bincount
    indices = targets * num_classes + preds
    cm = torch.bincount(indices, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).numpy()


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """2esma, w law el maqam = 0 el nateega NaN (ya3ni 'mesh mo3arraf') badal 1.0 aw 0."""
    out = np.full(num.shape, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    vals = values[mask]
    vals = vals[~np.isnan(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def metrics_from_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    artifact_class_ids: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    ben7seb men el confusion matrix:
    per-class IoU, Dice, Precision, Recall, mIoU, foreground_mIoU (artifact classes bas), fwIoU, Mean Dice, Pixel Acc.

    - el averages (mIoU, Mean Dice) bet-et7seb 3ala el classes el mawgooda fel ground truth bas,
      nafs tari2et src/train.py, fa el val mIoU fel training w el test mIoU hena momken yetqarno.
    - class mesh mawgooda khales (la fel GT wala fel prediction) qimetha NaN (mesh 1.0).
    """
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = DEFAULT_CLASS_NAMES if num_classes == NUM_CLASSES else [f"Class {i}" for i in range(num_classes)]
    if artifact_class_ids is None:
        artifact_class_ids = ARTIFACT_CLASS_IDS if num_classes == NUM_CLASSES else list(range(1, num_classes))

    # TP = diagonal, FP = majmo3 el 3amood - TP, FN = majmo3 el saf - TP
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)

    iou = _safe_div(tp, tp + fp + fn)
    dice = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    total = cm.sum()
    pixel_acc = float(tp.sum() / total) if total > 0 else float("nan")

    present = support > 0
    is_artifact = np.zeros(num_classes, dtype=bool)
    is_artifact[[i for i in artifact_class_ids if 0 <= i < num_classes]] = True

    # frequency-weighted IoU (mohem law fe class imbalance)
    freq = support / total if total > 0 else np.zeros_like(support)
    fw_iou = float(np.sum(freq * np.nan_to_num(iou)))

    fg_miou = _masked_mean(iou, present & is_artifact)

    return {
        "per_class_iou": {name: float(val) for name, val in zip(class_names, iou)},
        "per_class_dice": {name: float(val) for name, val in zip(class_names, dice)},
        "per_class_precision": {name: float(val) for name, val in zip(class_names, precision)},
        "per_class_recall": {name: float(val) for name, val in zip(class_names, recall)},
        "present_classes": [name for name, p in zip(class_names, present) if p],
        "mIoU": _masked_mean(iou, present),
        "foreground_mIoU": fg_miou,          # = mIoU 3ala el artifact classes bas
        "artifact_mIoU": fg_miou,            # nafs el qima, esm awda7
        "fwIoU": fw_iou,
        "mean_dice": _masked_mean(dice, present),
        "pixel_accuracy": pixel_acc,
        "confusion_matrix": cm.astype(np.int64),
    }


def evaluate_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Optional[List[str]] = None,
    ignore_index: Optional[int] = IGNORE_INDEX,
) -> Dict[str, object]:
    """
    benqayem batch wa7ed: logits b shape (B, num_classes, H, W) moqabel masks b shape (B, H, W).
    Lel test set kollo esta5dem evaluate_model (bey-gamma3 el confusion matrix 3ala kol el batches).
    """
    num_classes = logits.shape[1]
    preds = torch.argmax(logits, dim=1)
    cm = compute_confusion_matrix(preds, targets, num_classes, ignore_index=ignore_index)
    return metrics_from_confusion_matrix(cm, class_names=class_names)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    device,
    num_classes: int = NUM_CLASSES,
    ignore_index: Optional[int] = IGNORE_INDEX,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    beyqayem model 3ala loader kamel (masalan el test set).
    El confusion matrix betetgamma3 3ala kol el batches el awel, w ba3deen el metrics betet7seb marra wa7da
    (mesh average lel metrics beta3et kol batch, 3ashan da beyeddi arqam ghalat).
    """
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for batch in loader:
        x, y = batch[0], batch[1]
        logits = model(x.to(device))
        if logits.shape[-2:] != y.shape[-2:]:
            logits = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
        cm += compute_confusion_matrix(logits.argmax(1), y, num_classes, ignore_index=ignore_index)
    return metrics_from_confusion_matrix(cm, class_names=class_names)


# --------------------------------------------------------------------------------------
# Checkpoints / inference (lel demo w lel test evaluation)
# --------------------------------------------------------------------------------------
def load_model_from_checkpoint(ckpt_path: str, device="cpu") -> Tuple[torch.nn.Module, dict]:
    """
    bey-load model men checkpoint beta3 src/train.py ({model}_{loss}_best.pth).
    El checkpoint feeh el config elly et-train beeh, fa el model beyetbeni bnafs el settings.
    """
    from src.train import build_model, load_ckpt   # import hena 3ashan evaluate.py yeshtghal men gher train.py

    device = torch.device(device)
    ck = load_ckpt(ckpt_path, device)
    if ck.get("dry_run"):
        warnings.warn(f"{ckpt_path} comes from a DRY RUN (fake data): its predictions are meaningless.")
    cfg = ck["config"]
    for section in cfg["model"].values():            # el weights gaya men el checkpoint, mesh lazem nenazel ImageNet tany
        if "pretrained" in section:
            section["pretrained"] = False
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def predict_mask(model: torch.nn.Module, image_np: np.ndarray, image_size: int = IMAGE_SIZE, device="cpu") -> np.ndarray:
    """
    sora RGB (H, W, 3) uint8 -> mask (H, W) bel class ids, bel original size.
    Nafs el preprocessing beta3 el training belzabt: resize le image_size + ImageNet normalization.
    """
    from src.train import IMAGENET_MEAN, IMAGENET_STD

    h, w = image_np.shape[:2]
    resample = getattr(Image, "Resampling", Image).BILINEAR
    img = Image.fromarray(image_np).convert("RGB").resize((image_size, image_size), resample)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(device)
    logits = model(x)
    # benrag3 el logits lel size el asli (a7san men resize lel mask nafsaha)
    logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def mask_to_color(mask: np.ndarray, colors: np.ndarray = DEFAULT_CLASS_COLORS) -> np.ndarray:
    """benhawel integer mask (H, W) le RGB image (H, W, 3). Ay qima barra el classes (zay 255) betetla3 eswed."""
    mask = np.asarray(mask).astype(np.int64)
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(colors))
    out[valid] = colors[mask[valid]]
    return out


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str = "outputs/confusion_matrix.png",
    normalize: bool = True,
) -> None:
    """beyersem el confusion matrix ka-heatmap w ye-save-ha ka PNG"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    matrix = cm.astype(np.float64)
    # law normalize=True, ben2sem kol saf aala majmo3o aashan tezhar ka nesba (0 -> 1)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text = f"{val:.2f}" if normalize else f"{int(val)}"
            color = "white" if (normalize and val > 0.5) else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: str = "outputs/model_comparison.png",
) -> None:
    """Benqaren ben el models fe mIoU w Mean Dice ka grouped bar chart."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    models = list(results.keys())
    miou_scores = np.nan_to_num([results[m]["mIoU"] for m in models])
    dice_scores = np.nan_to_num([results[m]["mean_dice"] for m in models])

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, miou_scores, width, label="mIoU")
    bars2 = ax.bar(x + width / 2, dice_scores, width, label="Mean Dice")

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison (Overall)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 1) moqarna aala mostawa kol class (Grouped Bar Chart)
def plot_per_class_comparison(
    model_metrics: Dict[str, Dict[str, object]],
    metric_key: str = "per_class_iou",
    class_names: List[str] = DEFAULT_CLASS_NAMES,
    save_path: str = "outputs/per_class_comparison.png",
) -> None:
    """
    benqaren ben el models aala kol class lewahdo (IoU aw Dice).
    metric_key: "per_class_iou" aw "per_class_dice".
    Class mesh mawgooda fel data (NaN) betetketeb "n/a" badal ma teban 0.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    models = list(model_metrics.keys())
    n_models = len(models)
    x = np.arange(len(class_names))
    width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, model_name in enumerate(models):
        raw = [model_metrics[model_name][metric_key][c] for c in class_names]
        scores = np.nan_to_num(raw)
        offset = (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(x + offset, scores, width, label=model_name)
        for bar, r in zip(bars, raw):
            h = bar.get_height()
            label = "n/a" if np.isnan(r) else f"{h:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, label, ha="center", fontsize=7)

    label = "IoU" if "iou" in metric_key.lower() else "Dice"
    ax.set_ylabel(label)
    ax.set_title(f"Per-Class {label} Comparison Across Models")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 2) Qualitative Comparison Grid (el sowar gamb ba3d)
def plot_qualitative_comparison(
    images: np.ndarray,
    gt_masks: np.ndarray,
    model_preds: Dict[str, np.ndarray],
    class_names: List[str] = DEFAULT_CLASS_NAMES,
    colors: np.ndarray = DEFAULT_CLASS_COLORS,
    max_samples: int = 4,
    save_path: str = "outputs/qualitative_comparison.png",
) -> None:
    """
    beyersem grid: Input | Ground Truth | U-Net | DeepLabV3+ | SegFormer.
    images: (N, H, W, 3) uint8 aw float [0, 1]
    gt_masks: (N, H, W) int
    model_preds: dict esm el model -> array (N, H, W) int
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    model_names = list(model_preds.keys())
    n_samples = min(max_samples, len(images))
    n_cols = 2 + len(model_names)

    fig, axes = plt.subplots(n_samples, n_cols, figsize=(3.2 * n_cols, 3.0 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    headers = ["Input", "Ground Truth"] + model_names
    for row in range(n_samples):
        img = images[row]
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        axes[row, 0].imshow(img)
        axes[row, 1].imshow(mask_to_color(gt_masks[row], colors))
        for m_idx, name in enumerate(model_names):
            axes[row, 2 + m_idx].imshow(mask_to_color(model_preds[name][row], colors))

        for col in range(n_cols):
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(headers[col], fontsize=11, fontweight="bold")

    patches = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i] / 255.0, edgecolor="black", linewidth=0.5)
        for i in range(len(class_names))
    ]
    fig.legend(
        patches,
        class_names,
        loc="lower center",
        ncol=min(len(class_names), 4),
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.tight_layout(rect=[0, 0.09, 1, 1])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 3) Tahlel el aghlat / aswa2 sowar (FP=A7mar, FN=Azra2)
def plot_worst_case_errors(
    images: np.ndarray,
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    model_name: str = "SegFormer",
    top_k: int = 3,
    artifact_class_ids: Sequence[int] = ARTIFACT_CLASS_IDS,
    save_path: str = "outputs/error_analysis_worst_cases.png",
) -> List[Tuple[int, float]]:
    """
    beytal3 aswa2 top_k sowar (a2al artifact Dice) w yersmhom ma3 error overlay:
    A7mar = False Positive (artifact etqal enno mawgood w howa mesh mawgood)
    Azra2 = False Negative (artifact etfawet w ma etqafash)
    "Artifact" = ay pixel class-ha fe artifact_class_ids (Normal Tissue w Background mesh artifacts).
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    scores: List[Tuple[int, float]] = []
    eps = 1e-7
    for idx in range(len(gt_masks)):
        gt_fg = np.isin(gt_masks[idx], artifact_class_ids)
        pred_fg = np.isin(pred_masks[idx], artifact_class_ids)
        inter = np.logical_and(gt_fg, pred_fg).sum()
        dice = (2.0 * inter + eps) / (gt_fg.sum() + pred_fg.sum() + eps)
        scores.append((idx, float(dice)))

    scores.sort(key=lambda x: x[1])
    worst = scores[: min(top_k, len(scores))]

    fig, axes = plt.subplots(len(worst), 3, figsize=(10.5, 3.3 * len(worst)))
    if len(worst) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (idx, dice_val) in enumerate(worst):
        img = images[idx]
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        gt_fg = np.isin(gt_masks[idx], artifact_class_ids)
        pred_fg = np.isin(pred_masks[idx], artifact_class_ids)

        overlay = img.astype(np.float32).copy()
        fp_mask = np.logical_and(pred_fg, ~gt_fg)
        fn_mask = np.logical_and(~pred_fg, gt_fg)

        overlay[fp_mask] = 0.45 * overlay[fp_mask] + 0.55 * np.array([255, 0, 0], dtype=np.float32)
        overlay[fn_mask] = 0.45 * overlay[fn_mask] + 0.55 * np.array([0, 90, 255], dtype=np.float32)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(f"Sample #{idx}\nArtifact Dice: {dice_val:.3f}", fontsize=9)
        axes[row, 1].imshow(mask_to_color(gt_masks[idx]))
        axes[row, 2].imshow(overlay)

        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

        if row == 0:
            axes[row, 0].set_title("Input", fontsize=11, fontweight="bold")
            axes[row, 1].set_title("Ground Truth", fontsize=11, fontweight="bold")
            axes[row, 2].set_title(f"{model_name} Errors (Red=FP, Blue=FN)", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return worst


# 4) Efficiency vs. Accuracy Scatter Plot
def plot_efficiency_vs_accuracy(
    efficiency_data: Dict[str, Dict[str, float]],
    save_path: str = "outputs/efficiency_vs_accuracy.png",
) -> None:
    """
    benrsem scatter plot: X = Latency (ms), Y = mIoU, w hagem el noqta = params_m (Millions).
    Mesal lel input:
        {
            "U-Net": {"latency_ms": 18.5, "mIoU": 0.62, "params_m": 3.35},
            "DeepLabV3+": {"latency_ms": 27.0, "mIoU": 0.68, "params_m": 40.3},
            "SegFormer": {"latency_ms": 21.2, "mIoU": 0.72, "params_m": 13.7},
        }
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, info in efficiency_data.items():
        lat = info["latency_ms"]
        miou = info["mIoU"]
        params = info.get("params_m", 10.0)
        size = max(params * 18.0, 80.0)

        ax.scatter(lat, miou, s=size, alpha=0.75, edgecolors="black", linewidth=1.0, label=name)
        ax.annotate(
            f"{name}\n({params:.1f}M params)",
            (lat, miou),
            textcoords="offset points",
            xytext=(10, 8),
            fontsize=9,
        )

    ax.set_xlabel("Inference Latency (ms / image) — lower is faster")
    ax.set_ylabel("mIoU — higher is better")
    ax.set_title("Efficiency vs. Accuracy Trade-off")
    ax.set_ylim(0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 5) learning Curves (Train vs. Val Loss w mIoU)
def plot_learning_curves(
    history: Dict[str, List[float]],
    model_name: str = "U-Net",
    save_path: str = "outputs/learning_curves.png",
) -> None:
    """
    beyersem Train vs Val Loss w Train vs Val mIoU per epoch.
    history keys: train_loss, val_loss, train_miou (optional), val_miou.
    (El log CSV beta3 src/train.py feeh val_miou mesh train_miou; e2rah b pandas w 7awelo le dict of lists.)
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title(f"{model_name} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if "train_miou" in history:
        axes[1].plot(epochs, history["train_miou"], label="Train mIoU", marker="o", markersize=3)
    if "val_miou" in history:
        axes[1].plot(epochs, history["val_miou"], label="Val mIoU", marker="o", markersize=3)
    axes[1].set_title(f"{model_name} — mIoU Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 6) Gadwal el molakhas (CSV + Markdown)
def save_summary_table(
    rows: List[Dict[str, object]],
    csv_path: str = "outputs/summary_table.csv",
    md_path: str = "outputs/summary_table.md",
) -> str:
    """
    Ben-save table mogamma3 le kol el models ka CSV w Markdown (gahz lel slides aw README).
    """
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)

    headers = ["Model", "mIoU", "Foreground mIoU", "Mean Dice", "Pixel Acc", "Params (M)", "Latency (ms)"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + ["---:" for _ in headers[1:]]) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['Model']} | {r['mIoU']:.4f} | {r['Foreground mIoU']:.4f} | "
            f"{r['Mean Dice']:.4f} | {r['Pixel Acc']:.4f} | {r['Params (M)']:.1f} | {r['Latency (ms)']:.1f} |"
        )
    md_text = "\n".join(lines) + "\n"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    return md_text


if __name__ == "__main__":
    # smoke test sare3 b dummy data aashan negarrab kol el visualizations w el table
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Classes ({NUM_CLASSES}): {DEFAULT_CLASS_NAMES}")
    print(f"Artifact class ids: {ARTIFACT_CLASS_IDS} | non-artifact: {NON_ARTIFACT_CLASS_IDS}")

    B, C, H, W = 6, NUM_CLASSES, 128, 128
    dummy_images = np.random.randint(150, 240, (B, H, W, 3), dtype=np.uint8)
    dummy_targets = torch.randint(0, C, (B, H, W))

    model_logits = {
        "U-Net": torch.randn(B, C, H, W),
        "DeepLabV3+": torch.randn(B, C, H, W),
        "SegFormer": torch.randn(B, C, H, W),
    }

    all_metrics = {
        name: evaluate_logits(logits, dummy_targets, class_names=DEFAULT_CLASS_NAMES)
        for name, logits in model_logits.items()
    }
    model_preds = {
        name: torch.argmax(logits, dim=1).numpy()
        for name, logits in model_logits.items()
    }

    plot_confusion_matrix(
        all_metrics["SegFormer"]["confusion_matrix"],
        class_names=DEFAULT_CLASS_NAMES,
        save_path="outputs/confusion_matrix_dummy.png",
    )
    plot_model_comparison(all_metrics, save_path="outputs/model_comparison_dummy.png")
    plot_per_class_comparison(
        all_metrics,
        metric_key="per_class_iou",
        class_names=DEFAULT_CLASS_NAMES,
        save_path="outputs/per_class_iou_dummy.png",
    )

    plot_qualitative_comparison(
        dummy_images,
        dummy_targets.numpy(),
        model_preds,
        class_names=DEFAULT_CLASS_NAMES,
        max_samples=4,
        save_path="outputs/qualitative_comparison_dummy.png",
    )

    worst = plot_worst_case_errors(
        dummy_images,
        dummy_targets.numpy(),
        model_preds["SegFormer"],
        model_name="SegFormer",
        top_k=3,
        save_path="outputs/error_analysis_dummy.png",
    )

    efficiency_dummy = {
        "U-Net": {"latency_ms": 18.5, "mIoU": all_metrics["U-Net"]["mIoU"], "params_m": 3.35},
        "DeepLabV3+": {"latency_ms": 27.0, "mIoU": all_metrics["DeepLabV3+"]["mIoU"], "params_m": 40.3},
        "SegFormer": {"latency_ms": 21.2, "mIoU": all_metrics["SegFormer"]["mIoU"], "params_m": 13.7},
    }
    plot_efficiency_vs_accuracy(efficiency_dummy, save_path="outputs/efficiency_vs_accuracy_dummy.png")

    epochs = 10
    history_dummy = {
        "train_loss": np.linspace(1.6, 0.35, epochs).tolist(),
        "val_loss": np.linspace(1.7, 0.50, epochs).tolist(),
        "train_miou": np.linspace(0.25, 0.80, epochs).tolist(),
        "val_miou": np.linspace(0.22, 0.72, epochs).tolist(),
    }
    plot_learning_curves(history_dummy, model_name="SegFormer", save_path="outputs/learning_curves_dummy.png")

    summary_rows = []
    for name in ["U-Net", "DeepLabV3+", "SegFormer"]:
        m = all_metrics[name]
        eff = efficiency_dummy[name]
        summary_rows.append(
            {
                "Model": name,
                "mIoU": m["mIoU"],
                "Foreground mIoU": m["foreground_mIoU"],
                "Mean Dice": m["mean_dice"],
                "Pixel Acc": m["pixel_accuracy"],
                "Params (M)": eff["params_m"],
                "Latency (ms)": eff["latency_ms"],
            }
        )
    md_table = save_summary_table(
        summary_rows,
        csv_path="outputs/summary_table_dummy.csv",
        md_path="outputs/summary_table_dummy.md",
    )

    print("All dummy evaluation outputs saved in outputs/!")
    print(f"Worst-case samples (index, artifact Dice): {[(i, round(d, 3)) for i, d in worst]}\n")
    print(md_table)