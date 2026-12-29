"""Pathology-safe augmentations (Member 3). Betshtaghal lama train.augment = strong.

Mamnoo3 hena: blur, elastic, w cutout. "Out of Focus" w "Fold" classes 3andena, fa law 3amalna blur aw
tashweeh le patch saleema, el sora hateb2a feeha artifact wel mask beye2ol Normal Tissue.
"""
import numpy as np
import torch
from PIL import Image, ImageEnhance


def _uniform(a, b):                                  # torch RNG: kol DataLoader worker leeh seed mokhtalef
    return a + (b - a) * torch.rand(1).item()


def strong_transform(img, mask):
    """(image, mask) numpy uint8 -> nafs el shakl. El geometry 3ala el etnein, wel alwan 3ala el sora bas."""
    if _uniform(0, 1) < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    k = int(torch.randint(0, 4, (1,)))
    img, mask = np.rot90(img, k), np.rot90(mask, k)

    if _uniform(0, 1) < 0.5:                         # crop 75%..100% w nerag3o lel size el asly
        h, w = mask.shape
        s = _uniform(0.75, 1.0)
        ch, cw = int(h * s), int(w * s)
        y, x = int(_uniform(0, h - ch + 1)), int(_uniform(0, w - cw + 1))
        box = (x, y, x + cw, y + ch)
        img = np.array(Image.fromarray(np.ascontiguousarray(img)).resize((w, h), Image.Resampling.BILINEAR, box=box))
        mask = np.array(Image.fromarray(np.ascontiguousarray(mask)).resize((w, h), Image.Resampling.NEAREST, box=box))

    if _uniform(0, 1) < 0.8:                         # ekhtelaf el sabgha (stain) ben el ma3amel
        pil = Image.fromarray(np.ascontiguousarray(img))
        for enhance, r in ((ImageEnhance.Brightness, 0.15), (ImageEnhance.Contrast, 0.15), (ImageEnhance.Color, 0.2)):
            pil = enhance(pil).enhance(_uniform(1 - r, 1 + r))
        hsv = np.array(pil.convert("HSV"))
        hsv[..., 0] = (hsv[..., 0].astype(int) + round(_uniform(-6, 6))) % 256
        img = np.array(Image.fromarray(hsv, "HSV").convert("RGB"))
    return img, mask


def build_transform(cfg):
    name = cfg["train"].get("augment", "basic")
    if name == "basic":
        return None                                  # flips + rot90 el mawgooda fe dataset.py
    if name == "strong":
        return strong_transform
    raise ValueError(f"Unknown train.augment '{name}' (expected basic | strong)")
