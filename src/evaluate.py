import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


# asamy el classes el eftaradeya (hatetghayar lama configs/config.yaml yegehz)
DEFAULT_CLASS_NAMES = [
    "Background",
    "Tissue Fold",
    "Air Bubble",
    "Ink / Pen Mark",
    "Out-of-Focus",
    "Foreign Object",
]

# alwan sabta le kol class aashan el masks teban wadeha fe el qualitative grid
DEFAULT_CLASS_COLORS = np.array(
    [
        [30, 30, 30],      # Background (romady ghame2)
        [230, 25, 75],     # Tissue Fold (a7mar)
        [60, 180, 75],     # Air Bubble (a5dar)
        [0, 130, 200],     # Ink / Pen Mark (azra2)
        [245, 130, 48],    # Out-of-Focus (borto2aly)
        [145, 30, 180],    # Foreign Object (banafsegy)
    ],
    dtype=np.uint8,
)


def compute_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> np.ndarray:
    """
    benhseb el confusion matrix b-shape (num_classes, num_classes):
    el rows = ground truth, el cols = predicted
    """
    # benfok el tensors le 1D w nengelehom aala el CPU aashan nehseb b-sor3a
    preds = preds.detach().cpu().view(-1)
    targets = targets.detach().cpu().view(-1)

    # law fe class ID 3ayzeen netgahlo (masalan padding) bensheelo
    if ignore_index is not None:
        valid = targets != ignore_index
        preds = preds[valid]
        targets = targets[valid]

    # neta'aked en kol el values gowa el range el sah (0 -> num_classes - 1)
    valid_range = (targets >= 0) & (targets < num_classes) & (preds >= 0) & (preds < num_classes)
    preds = preds[valid_range]
    targets = targets[valid_range]

    # benhawel kol (target, pred) le index wa7ed w ne3eddo b bincount
    indices = targets * num_classes + preds
    cm = torch.bincount(indices, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).numpy()


def metrics_from_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    eps: float = 1e-7,
) -> Dict[str, object]:
    """
    ben7seb men el confusion matrix:
    per-class IoU, Dice, Precision, Recall, mIoU, foreground_mIoU, fwIoU, Mean Dice, w Pixel Acc.
    """
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    # TP = diagonal, FP = majmo3 el 3amood - TP, FN = majmo3 el saf - TP
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.float64)

    # benzeed eps soghayara aashan man2semsh aala sefr
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    pixel_acc = tp.sum() / (cm.sum() + eps)

    # frequency-weighted IoU (mohem law fe class imbalance)
    freq = support / (support.sum() + eps)
    fw_iou = float(np.sum(freq * iou))

    # foreground mIoU (men gheir class 0 / Background)
    fg_miou = float(np.mean(iou[1:])) if num_classes > 1 else float(np.mean(iou))

    return {
        "per_class_iou": {name: float(val) for name, val in zip(class_names, iou)},
        "per_class_dice": {name: float(val) for name, val in zip(class_names, dice)},
        "per_class_precision": {name: float(val) for name, val in zip(class_names, precision)},
        "per_class_recall": {name: float(val) for name, val in zip(class_names, recall)},
        "mIoU": float(np.mean(iou)),
        "foreground_mIoU": fg_miou,
        "fwIoU": fw_iou,
        "mean_dice": float(np.mean(dice)),
        "pixel_accuracy": float(pixel_acc),
        "confusion_matrix": cm,
    }


def evaluate_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Optional[List[str]] = None,
    ignore_index: Optional[int] = None,
) -> Dict[str, object]:
    """
    benqayem el logits b shape (B, num_classes, H, W) moqabel masks b shape (B, H, W).
    """
    num_classes = logits.shape[1]
    # Benakhtar el class elly leeh a3la score le kol pixel
    preds = torch.argmax(logits, dim=1)
    cm = compute_confusion_matrix(preds, targets, num_classes, ignore_index=ignore_index)
    return metrics_from_confusion_matrix(cm, class_names=class_names)


def mask_to_color(mask: np.ndarray, colors: np.ndarray = DEFAULT_CLASS_COLORS) -> np.ndarray:
    """benhawel integer mask (H, W) le RGB image (H, W, 3) aashan el visualization."""
    mask_clipped = np.clip(mask.astype(np.int64), 0, len(colors) - 1)
    return colors[mask_clipped]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str = "outputs/confusion_matrix.png",
    normalize: bool = True,
) -> None:
    """beyersem el confusion matrix ka-heatmap w ye-save-ha ka PNG"""
    # law folder outputs mesh mawgood bey-create-o automatic
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    matrix = cm.astype(np.float64)
    # law normalize=True, ben2sem kol saf aala majmo3o aashan tezhar ka nesba (0 -> 1)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))

    # benekteb el rakam gowa kol moraba3 w neghayar lon el kalam aashan yeban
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
    miou_scores = [results[m]["mIoU"] for m in models]
    dice_scores = [results[m]["mean_dice"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    # benrsem bar chart gamb ba3d le kol model (wa7ed mIoU w wa7ed Mean Dice)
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

    # benhot el value fo' kol bar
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
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    models = list(model_metrics.keys())
    n_models = len(models)
    x = np.arange(len(class_names))
    width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, model_name in enumerate(models):
        scores = [model_metrics[model_name][metric_key][c] for c in class_names]
        offset = (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(x + offset, scores, width, label=model_name)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", fontsize=7)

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
        # Law el sora float (0 -> 1) benhawelha le uint8 (0 -> 255)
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

    # legend lel classes fe akher el figure men taht
    patches = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i] / 255.0, edgecolor="black", linewidth=0.5)
        for i in range(len(class_names))
    ]
    fig.legend(
        patches,
        class_names,
        loc="lower center",
        ncol=min(len(class_names), 6),
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# 3) Tahlel el aghlat / aswa2 sowar (FP=A7mar, FN=Azra2)
def plot_worst_case_errors(
    images: np.ndarray,
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    model_name: str = "SegFormer",
    top_k: int = 3,
    background_id: int = 0,
    save_path: str = "outputs/error_analysis_worst_cases.png",
) -> List[Tuple[int, float]]:
    """
    beytal3 aswa2 top_k sowar (a2al foreground Dice) w yersmhom ma3 error overlay:
    A7mar = False Positive (artifact etqal enno mawgood w howa mesh mawgood)
    Azra2 = False Negative (artifact etfawet w ma etqafash)
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    scores: List[Tuple[int, float]] = []
    eps = 1e-7
    for idx in range(len(gt_masks)):
        gt_fg = gt_masks[idx] != background_id
        pred_fg = pred_masks[idx] != background_id
        inter = np.logical_and(gt_fg, pred_fg).sum()
        dice = (2.0 * inter + eps) / (gt_fg.sum() + pred_fg.sum() + eps)
        scores.append((idx, float(dice)))

    # Benrattebhom men el aswa2 (a2al Dice) lel a7san
    scores.sort(key=lambda x: x[1])
    worst = scores[: min(top_k, len(scores))]

    fig, axes = plt.subplots(len(worst), 3, figsize=(10.5, 3.3 * len(worst)))
    if len(worst) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (idx, dice_val) in enumerate(worst):
        img = images[idx]
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        gt_fg = gt_masks[idx] != background_id
        pred_fg = pred_masks[idx] != background_id

        # FP = a7mar, FN = azra2, w el sah (TP/TN) byefdal b alpha shaffaf aala el sora el asliya
        overlay = img.astype(np.float32).copy()
        fp_mask = np.logical_and(pred_fg, ~gt_fg)
        fn_mask = np.logical_and(~pred_fg, gt_fg)

        overlay[fp_mask] = 0.45 * overlay[fp_mask] + 0.55 * np.array([255, 0, 0], dtype=np.float32)
        overlay[fn_mask] = 0.45 * overlay[fn_mask] + 0.55 * np.array([0, 90, 255], dtype=np.float32)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(f"Sample #{idx}\nFG Dice: {dice_val:.3f}", fontsize=9)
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
            "U-Net": {"latency_ms": 18.5, "mIoU": 0.62, "params_m": 31.0},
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
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Subplot bta3 el Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title(f"{model_name} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Subplot bta3 el mIoU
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

    # Benseev el CSV file
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # benebny el Markdown table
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
    # smoke test sare3 b dummy data aashan negarrab kol el 6 visualizations w el table
    torch.manual_seed(42)
    np.random.seed(42)

    B, C, H, W = 6, len(DEFAULT_CLASS_NAMES), 128, 128
    dummy_images = np.random.randint(150, 240, (B, H, W, 3), dtype=np.uint8)
    dummy_targets = torch.randint(0, C, (B, H, W))

    # benebny predictions dummy le 3 models
    model_logits = {
        "U-Net": torch.randn(B, C, H, W),
        "DeepLabV3+": torch.randn(B, C, H, W),
        "SegFormer": torch.randn(B, C, H, W),
    }

    # benebny el metrics le kol model
    all_metrics = {
        name: evaluate_logits(logits, dummy_targets, class_names=DEFAULT_CLASS_NAMES)
        for name, logits in model_logits.items()
    }
    model_preds = {
        name: torch.argmax(logits, dim=1).numpy()
        for name, logits in model_logits.items()
    }

    # ben-save Confusion Matrix + Overall Comparison + Per-Class Comparison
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

    # ben-save Qualitative Comparison Grid
    plot_qualitative_comparison(
        dummy_images,
        dummy_targets.numpy(),
        model_preds,
        class_names=DEFAULT_CLASS_NAMES,
        max_samples=4,
        save_path="outputs/qualitative_comparison_dummy.png",
    )

    # ben-save Worst-Case Error Analysis
    worst = plot_worst_case_errors(
        dummy_images,
        dummy_targets.numpy(),
        model_preds["SegFormer"],
        model_name="SegFormer",
        top_k=3,
        save_path="outputs/error_analysis_dummy.png",
    )

    # ben-save Efficiency vs. Accuracy
    efficiency_dummy = {
        "U-Net": {"latency_ms": 18.5, "mIoU": all_metrics["U-Net"]["mIoU"], "params_m": 31.0},
        "DeepLabV3+": {"latency_ms": 27.0, "mIoU": all_metrics["DeepLabV3+"]["mIoU"], "params_m": 40.3},
        "SegFormer": {"latency_ms": 21.2, "mIoU": all_metrics["SegFormer"]["mIoU"], "params_m": 13.7},
    }
    plot_efficiency_vs_accuracy(efficiency_dummy, save_path="outputs/efficiency_vs_accuracy_dummy.png")

    # ben-save Learning Curves
    epochs = 10
    history_dummy = {
        "train_loss": np.linspace(1.6, 0.35, epochs).tolist(),
        "val_loss": np.linspace(1.7, 0.50, epochs).tolist(),
        "train_miou": np.linspace(0.25, 0.80, epochs).tolist(),
        "val_miou": np.linspace(0.22, 0.72, epochs).tolist(),
    }
    plot_learning_curves(history_dummy, model_name="SegFormer", save_path="outputs/learning_curves_dummy.png")

    # ben-save Summary Table (CSV + Markdown)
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
    print(f"Worst-case samples (index, FG Dice): {[(i, round(d, 3)) for i, d in worst]}\n")
    print(md_table)