"""SegFormer (Member 4): MiT-B1 encoder (ImageNet) + MLP decoder, men Hugging Face transformers.

    input  : (B, 3, H, W) float tensor
    output : (B, num_classes, H, W) raw logits (no softmax)
"""
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

BACKBONE = "nvidia/mit-b1"


class SegFormer(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        if pretrained:                               # el encoder metdarrab 3ala ImageNet, wel decoder gdeed
            self.net = SegformerForSemanticSegmentation.from_pretrained(BACKBONE, num_labels=num_classes)
        else:                                        # nafs el B1 men gher weights
            self.net = SegformerForSemanticSegmentation(SegformerConfig(
                num_labels=num_classes, depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=256))

    def forward(self, x):
        out = self.net(pixel_values=x).logits        # 1/4 men el size
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(cfg):
    return SegFormer(cfg["num_classes"], pretrained=cfg["model"].get("segformer", {}).get("pretrained", True))
