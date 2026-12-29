"""Helpers lel notebooks: bete2ra natayeg training khelset men results/<run>/ w tersemha.

kol folder feeh:
    log.csv    : arqam kol epoch (train/val)
    test.json  : arqam el test set (IoU, Dice, confusion matrix)
    preds.png  : amsela men el validation (Image | Ground truth | Prediction)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import DEFAULT_CLASS_COLORS, DEFAULT_CLASS_NAMES

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_run(name):
    """beyraga3 (log DataFrame, test dict)."""
    log = pd.read_csv(RESULTS / name / "log.csv").set_index("epoch")
    return log, json.loads((RESULTS / name / "test.json").read_text(encoding="utf-8"))


def plot_curves(log, title):
    """el loss w el mIoU le kol epoch, w khat 3and a7san epoch."""
    best = log["val_miou"].idxmax()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(log.index, log["train_loss"], label="train", color="#4C72B0")
    ax[0].plot(log.index, log["val_loss"], label="validation", color="#DD8452")
    ax[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
    ax[1].plot(log.index, log["val_miou"], label="mIoU", color="#4C72B0")
    ax[1].plot(log.index, log["val_mdice"], label="mean Dice", color="#55A868")
    ax[1].scatter([best], [log.loc[best, "val_miou"]], color="#C44E52", zorder=3)
    ax[1].annotate(f"best: {log.loc[best, 'val_miou']:.3f} (epoch {best})", (best, log.loc[best, "val_miou"]),
                   textcoords="offset points", xytext=(0, -20), ha="center", color="#C44E52")
    ax[1].set(title="Validation metrics", xlabel="epoch")
    for a in ax:
        a.axvline(best, color="#C44E52", ls="--", lw=1, alpha=0.6); a.grid(alpha=0.25); a.legend()
    fig.suptitle(title); fig.tight_layout(); plt.show()


def test_table(test):
    """table le kol class mawgooda fel test, w akher satr el average."""
    t = pd.DataFrame({m: [test[f"per_class_{k}"][c] for c in test["present_classes"]] for m, k in
                      (("IoU", "iou"), ("Dice", "dice"), ("Precision", "precision"), ("Recall", "recall"))},
                     index=test["present_classes"])
    t.loc["Average"] = t.mean()
    return t.round(3)


def plot_test(test, title):
    """shemal: IoU le kol class. yemeen: confusion matrix (kol satr magmoo3o 100%)."""
    names = test["present_classes"]
    ids = [DEFAULT_CLASS_NAMES.index(n) for n in names]
    cm = np.array(test["confusion_matrix"], dtype=float)[np.ix_(ids, ids)]
    cm = 100 * cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})

    bars = ax[0].barh(names, [test["per_class_iou"][n] for n in names], color=DEFAULT_CLASS_COLORS[ids] / 255,
                      edgecolor="black", linewidth=0.5)
    ax[0].bar_label(bars, fmt="%.3f", padding=3); ax[0].invert_yaxis()
    ax[0].axvline(test["mIoU"], color="black", ls="--", lw=1, label=f"mIoU = {test['mIoU']:.3f}")
    ax[0].set(title="Per-class IoU (test)", xlim=(0, 1.12)); ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24))

    ax[1].imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(ids)):
        for j in range(len(ids)):
            ax[1].text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", color="white" if cm[i, j] > 50 else "black")
    ax[1].set_xticks(range(len(ids)), names, rotation=25, ha="right"); ax[1].set_yticks(range(len(ids)), names)
    ax[1].set(title="Confusion matrix (test, % of true class)", xlabel="Predicted", ylabel="Ground truth")
    fig.suptitle(title); fig.tight_layout(); plt.show()


def show_predictions(name, width=850):
    from IPython.display import Image, display
    display(Image(str(RESULTS / name / "preds.png"), width=width))
