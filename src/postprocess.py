"""Post-processing (Member 4): TTA w tandeef el no'at el soghayara. Mafeesh training hena, da ba3d el prediction bas.

    tta_probs(model, x)              : average el prediction 3ala 4 flips
    remove_small_regions(mask, n)    : ay goz' a2al men n pixels beya5od el class elly 7awaleh
"""
import numpy as np
import torch
from scipy import ndimage

FLIPS = ((), (-1,), (-2,), (-2, -1))                 # el asl, yemeen/shemal, fo'/ta7t, el etnein


@torch.no_grad()
def tta_probs(model, x):
    """x: (B, 3, H, W) > probabilities (B, C, H, W). ben3mel flip lel sora, w nerag3 el output makano tany."""
    total = 0
    for dims in FLIPS:
        logits = model(torch.flip(x, dims) if dims else x)
        probs = logits.float().softmax(1)
        total = total + (torch.flip(probs, dims) if dims else probs)
    return total / len(FLIPS)


def remove_small_regions(mask, min_size):
    """mask: (H, W) int. beyeshtaghal 3ala kol class, w beymla el goz' el soghayar b aktar class 7awaleh."""
    out = mask.copy()
    for c in np.unique(mask):
        regions, n = ndimage.label(mask == c)
        if n == 0:
            continue
        sizes = np.bincount(regions.ravel(), minlength=n + 1)
        for i, box in enumerate(ndimage.find_objects(regions), 1):
            if sizes[i] >= min_size:
                continue
            # nekabbar el box 1 pixel 3ashan neshoof el geeran
            box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
            here = regions[box] == i
            ring = ndimage.binary_dilation(here) & ~here
            if ring.any():
                out[box][here] = np.bincount(mask[box][ring]).argmax()
    return out
