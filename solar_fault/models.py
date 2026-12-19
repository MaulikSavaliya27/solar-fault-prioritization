"""Network definitions for stage 2 (classification) and stage 3 (segmentation)."""
from __future__ import annotations

import torch
import torchvision
from torch import nn
from torch.nn import functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def gray_to_input(x: torch.Tensor) -> torch.Tensor:
    """(N,H,W) uint8 or 0-1 float, one channel -> (N,3,H,W) normalised as the pretrained weights expect."""
    x = x.float() / 255 if x.dtype == torch.uint8 else x
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)


def build_classifier(arch: str, n_classes: int, pretrained: bool = False) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    if arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
    elif arch == "resnet18":
        m = torchvision.models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        raise ValueError(f"unknown classifier {arch}; use convnext_tiny or resnet18")
    return m


class Up(nn.Module):
    def __init__(self, inp: int, skip: int, out: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inp + skip, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x if skip is None else torch.cat([x, skip], 1))


class UNetResNet34(nn.Module):
    """U-Net decoder on a ResNet-34 encoder. One output per class, because EL classes may overlap."""

    def __init__(self, n_classes: int, pretrained: bool = False):
        super().__init__()
        r = torchvision.models.resnet34(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # 1/2, 64 channels
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4  # 1/4 to 1/32
        self.up4, self.up3 = Up(512, 256, 256), Up(256, 128, 128)
        self.up2, self.up1, self.up0 = Up(128, 64, 64), Up(64, 64, 32), Up(32, 0, 16)
        self.head = nn.Conv2d(16, n_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        x = self.up4(self.enc4(s3), s3)
        x = self.up1(self.up2(self.up3(x, s2), s1), s0)
        return self.head(self.up0(x))


def layer_table(model: nn.Module, x: torch.Tensor, depth: int = 1) -> list[dict]:
    """Name, type, output shape and parameter count of each block, in call order."""
    rows, hooks = [], []
    for name, mod in model.named_modules():
        if name and name.count(".") < depth:
            def hook(m, _, out, name=name):
                rows.append({"block": name, "type": type(m).__name__,
                             "output": "x".join(map(str, out.shape[1:])) if torch.is_tensor(out) else "-",
                             "parameters": sum(p.numel() for p in m.parameters())})
            hooks.append(mod.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    model.train(was_training)
    return rows
