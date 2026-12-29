"""Losses (Member 3). train.loss fe configs/config.yaml:

    ce       : CrossEntropy 3adeya (el baseline)
    wce      : CrossEntropy b train.class_weights (men el EDA)
    focal    : beterakkez 3ala el pixels el sa3ba
    dice     : beteraz el tadakhol (overlap) le kol class
    ce_dice  : ce + dice
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, ignore_index=255, eps=1.0):
        super().__init__()
        self.ignore_index, self.eps = ignore_index, eps

    def forward(self, logits, target):
        logits = logits.float()                      # float16 beyefeed fe gam3 pixels keteer
        valid = target != self.ignore_index
        probs = logits.softmax(1) * valid[:, None]
        onehot = F.one_hot(target.where(valid, 0), logits.shape[1]).permute(0, 3, 1, 2).float() * valid[:, None]
        inter = (probs * onehot).sum((0, 2, 3))
        total = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
        present = onehot.sum((0, 2, 3)) > 0          # el classes elly fel batch bas
        if not present.any():
            return logits.sum() * 0.0
        dice = (2 * inter + self.eps) / (total + self.eps)
        return 1 - dice[present].mean()


class FocalLoss(nn.Module):
    def __init__(self, ignore_index=255, gamma=2.0):
        super().__init__()
        self.ignore_index, self.gamma = ignore_index, gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits.float(), target, ignore_index=self.ignore_index, reduction="none")
        valid = target != self.ignore_index
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce)[valid].sum() / valid.sum().clamp(min=1)


class SumLoss(nn.Module):
    def __init__(self, *losses):
        super().__init__()
        self.losses = nn.ModuleList(losses)

    def forward(self, logits, target):
        return sum(l(logits, target) for l in self.losses)


def build_loss(cfg):
    name, ign = cfg["train"]["loss"].lower(), cfg["ignore_index"]
    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ign)
    if name == "wce":
        return nn.CrossEntropyLoss(weight=torch.tensor(cfg["train"]["class_weights"], dtype=torch.float), ignore_index=ign)
    if name == "focal":
        return FocalLoss(ign)
    if name == "dice":
        return DiceLoss(ign)
    if name == "ce_dice":
        return SumLoss(nn.CrossEntropyLoss(ignore_index=ign), DiceLoss(ign))
    raise ValueError(f"Unknown train.loss '{name}' (expected ce | wce | focal | dice | ce_dice)")
