"""DeepLabV3+ (Member 3): ResNet-50 (ImageNet) encoder + ASPP + decoder.

    input  : (B, 3, H, W) float tensor
    output : (B, num_classes, H, W) raw logits (no softmax)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


def conv_bn(in_ch, out_ch, k=1, dilation=1, groups=1):
    pad = dilation * (k // 2)
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, k, padding=pad, dilation=dilation, groups=groups, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


def separable(in_ch, out_ch, dilation=1):
    # depthwise + pointwise: parameters a2al beketeer men conv 3adeya
    return nn.Sequential(conv_bn(in_ch, in_ch, 3, dilation, groups=in_ch), conv_bn(in_ch, out_ch))


class ASPP(nn.Module):
    """kaza dilation 3ala nafs el features, 3ashan el model yeshoof el artifacts el soghayara wel kebeera."""

    def __init__(self, in_ch, out_ch=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn(in_ch, out_ch)] + [separable(in_ch, out_ch, r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1), nn.ReLU(inplace=True))
        self.project = nn.Sequential(conv_bn(out_ch * (len(rates) + 2), out_ch), nn.Dropout(0.1))

    def forward(self, x):
        pooled = self.pool(x).expand(-1, -1, *x.shape[-2:])
        return self.project(torch.cat([b(x) for b in self.branches] + [pooled], dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        # layer4 b dilation badal stride: el features tefdal 1/16 men el sora badal 1/32
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None,
                     replace_stride_with_dilation=[False, False, True])
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.aspp = ASPP(2048)
        self.low = conv_bn(256, 48)                  # low-level features (1/4) lel 7odood
        self.decoder = nn.Sequential(separable(256 + 48, 256), separable(256, 256), nn.Conv2d(256, num_classes, 1))

    def forward(self, x):
        low = self.layer1(self.stem(x))
        high = self.aspp(self.layer4(self.layer3(self.layer2(low))))
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        out = self.decoder(torch.cat([high, self.low(low)], dim=1))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(cfg):
    return DeepLabV3Plus(cfg["num_classes"], pretrained=cfg["model"].get("deeplab", {}).get("pretrained", True))
