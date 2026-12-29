"""Final analysis (Member 5 + Member 4): beyshaghal el 3 models el metdarrabeen 3ala el data w beytalla3 results/analysis/.

    python src/analyze.py --data-root /content/data --ckpt-dir <folder feeh el 3 *_best.pth>

El output:
    efficiency.json      : parameters, latency, throughput, VRAM (kollohom 3ala nafs el GPU)
    test_cm.npz          : confusion matrix le KOL patch fel test, le kol model
    postprocess_cm.npz   : nafs el haga le SegFormer b TTA w remove_small_regions (val w test)
    examples/            : amsela 3ashwa'eya w aswa' amsela (sora, ground truth, w el 3 predictions)
    samples/             : sowar lel demo
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import GrandQCDataset
from src.evaluate import ARTIFACT_CLASS_IDS, DEFAULT_CLASS_NAMES, load_model_from_checkpoint
from src.postprocess import remove_small_regions, tta_probs

MODELS = {"unet_ce": "U-Net", "deeplab_ce": "DeepLabV3+", "segformer_ce": "SegFormer"}
N, IGNORE = 7, 255
MIN_SIZES = (64, 256)


def patch_cm(target, pred):
    """confusion matrix le patch wa7da (satr = ground truth, 3amood = prediction)."""
    keep = target != IGNORE
    return np.bincount(target[keep].astype(int) * N + pred[keep], minlength=N * N).reshape(N, N)


def miou(cm):
    tp = np.diag(cm).astype(float); union = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    return (tp[present] / union[present]).mean()


def artifact_dice(cm):
    """Dice: artifact (ay no3) wala la', le kol patch."""
    a = list(ARTIFACT_CLASS_IDS)
    tp = cm[..., a, :][..., :, a].sum((-1, -2))
    return 2 * tp / np.maximum(cm[..., a, :].sum((-1, -2)) + cm[..., :, a].sum((-1, -2)), 1)


def forward(model, x, amp, tta=False):
    with torch.no_grad(), torch.autocast(x.device.type, enabled=amp):
        return (tta_probs(model, x) if tta else model(x)).argmax(1).byte().cpu().numpy()


def efficiency(model, device, amp, runs=100):
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    def clock(batch, n):
        x = torch.randn(batch, 3, 512, 512, device=device)
        for _ in range(max(n // 5, 1)): forward_only(x)
        sync(); t = time.perf_counter()
        for _ in range(n): forward_only(x)
        sync(); return (time.perf_counter() - t) / n
    def forward_only(x):
        with torch.no_grad(), torch.autocast(device.type, enabled=amp): model(x)
    if device.type == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    latency = clock(1, runs)
    vram = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else float("nan")
    return {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "latency_ms": 1000 * latency,
            "vram_mb": vram, "images_per_s": 8 / clock(8, max(runs // 4, 1))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True); p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out", default=str(ROOT / "results" / "analysis")); p.add_argument("--runs", type=int, default=100)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = device.type == "cuda"
    out = Path(args.out); (out / "examples").mkdir(parents=True, exist_ok=True); (out / "samples").mkdir(exist_ok=True)

    models, eff = {}, {}
    for run, name in MODELS.items():
        models[run] = load_model_from_checkpoint(str(Path(args.ckpt_dir) / f"{run}_best.pth"), device)[0]
        eff[run] = efficiency(models[run], device, amp, args.runs)
        models[run].cpu()                            # 3ashan el VRAM yeb2a le kol model lewahdo
        print(f"{name:11s} {eff[run]['params_m']:5.2f}M | {eff[run]['latency_ms']:6.1f} ms | "
              f"{eff[run]['images_per_s']:6.1f} img/s | {eff[run]['vram_mb']:6.0f} MB", flush=True)
    models = {r: m.to(device) for r, m in models.items()}
    eff["device"] = torch.cuda.get_device_name(0) if amp else "cpu"
    (out / "efficiency.json").write_text(json.dumps(eff, indent=2), encoding="utf-8")

    def loader(split):
        ds = GrandQCDataset(ROOT / "data" / "splits" / f"{split}.csv", args.data_root)
        return ds, DataLoader(ds, batch_size=8, num_workers=2, pin_memory=amp)

    # 1) el 3 models 3ala el test, w SegFormer b el post-processing 3ala val w test
    cms = {r: [] for r in models}
    variants = ["plain", "tta"] + [f"{b}_min{m}" for b in ("plain", "tta") for m in MIN_SIZES]
    post = {(s, v): [] for s in ("val", "test") for v in variants}
    test_ds = None
    for split in ("val", "test"):
        ds, dl = loader(split)
        if split == "test": test_ds = ds
        t = time.time()
        for b, (x, y) in enumerate(dl):
            x, y = x.to(device), y.numpy()
            preds = {r: forward(m, x, amp) for r, m in models.items() if split == "test" or r == "segformer_ce"}
            base = {"plain": preds["segformer_ce"], "tta": forward(models["segformer_ce"], x, amp, tta=True)}
            for i in range(len(y)):
                if split == "test":
                    for r in models: cms[r].append(patch_cm(y[i], preds[r][i]))
                for k, pr in base.items():
                    post[split, k].append(patch_cm(y[i], pr[i]))
                    for m in MIN_SIZES:
                        post[split, f"{k}_min{m}"].append(patch_cm(y[i], remove_small_regions(pr[i], m)))
            if (b + 1) % 50 == 0:
                print(f"{split}: {b + 1}/{len(dl)} batches, {time.time() - t:.0f}s", flush=True)
    cms = {r: np.stack(c).astype(np.int32) for r, c in cms.items()}
    np.savez_compressed(out / "test_cm.npz", **cms)
    np.savez_compressed(out / "postprocess_cm.npz", **{f"{s}__{v}": np.stack(c).astype(np.int32) for (s, v), c in post.items()})
    for r, name in MODELS.items(): print(f"TEST {name:11s} mIoU {miou(cms[r].sum(0)):.4f}")
    for v in variants: print(f"SegFormer {v:13s} val {miou(np.sum(post['val', v], 0)):.4f} | test {miou(np.sum(post['test', v], 0)):.4f}")

    # 2) amsela: wa7da 3ashwa'eya le kol artifact (seed sabet, mesh mon2aya), w aswa' 4 le SegFormer
    gt = cms["segformer_ce"].sum(2); share = gt / np.maximum(gt.sum(1, keepdims=True), 1); labeled = gt.sum(1) > 0.5 * 512 * 512
    rng, picks = np.random.default_rng(42), []
    for c in ARTIFACT_CLASS_IDS:
        pool = np.where((share[:, c] > 0.05) & labeled)[0]
        if len(pool): picks.append((f"random_{c}", int(rng.choice(pool))))
    score = artifact_dice(cms["segformer_ce"]); has = (share[:, list(ARTIFACT_CLASS_IDS)].sum(1) > 0.05) & labeled
    slides = set()
    for i in np.argsort(np.where(has, score, 9)):
        s = test_ds.df.loc[i, "slide"]
        if s not in slides and has[i]: slides.add(s); picks.append((f"worst_{len(slides)}", int(i)))
        if len(slides) == 4: break
    info = []
    for tag, i in picks:
        x, y = test_ds[i]
        Image.open(Path(args.data_root) / test_ds.df.loc[i, "image"]).convert("RGB").save(out / "examples" / f"{tag}_image.jpg", quality=92)
        Image.fromarray(y.numpy().astype(np.uint8)).save(out / "examples" / f"{tag}_gt.png")
        for r, m in models.items():
            Image.fromarray(forward(m, x[None].to(device), amp)[0]).save(out / "examples" / f"{tag}_{r}.png")
        info.append({"tag": tag, "index": i, "organ": test_ds.df.loc[i, "organ"], **{r: float(artifact_dice(cms[r][i])) for r in models}})
    pd.DataFrame(info).to_csv(out / "examples" / "info.csv", index=False)

    # 3) sowar lel demo: 2 le kol artifact + 2 sowar saleema
    for c in (0, *ARTIFACT_CLASS_IDS):
        pool = np.where((share[:, c] > (0.99 if c == 0 else 0.15)) & labeled)[0]
        for k, i in enumerate(rng.choice(pool, min(2, len(pool)), replace=False) if len(pool) else [], 1):
            name = DEFAULT_CLASS_NAMES[c].lower().replace("&", "and").replace(" ", "_")
            Image.open(Path(args.data_root) / test_ds.df.loc[int(i), "image"]).convert("RGB").save(out / "samples" / f"{name}_{k}.jpg", quality=92)
    print("khelesna:", out)


if __name__ == "__main__":
    main()
