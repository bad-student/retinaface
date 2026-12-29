"""Pluggable pure-PyTorch Backbones for RetinaFace ablation studies.

Every backbone obeys the exact same contract:
  - Input : (B, 3, H, W)
  - Output: (c3, c4, c5) at strides (8, 16, 32)
  - Attribute: self.out_channels = (ch_c3, ch_c4, ch_c5)

All lightweight backbones share the same output channels (64, 128, 256) so the
FPN/SSH Neck and Detection Heads stay 100% locked across backbone ablations!
"""

import torch
import torch.nn as nn

from .blocks import (
    C3Block,
    ConvBNAct,
    ConvNeXtBlock,
    DSConv,
    FusedMBConv,
    MBConv,
    RepVGGBlock,
    ShuffleV2Block,
)


class MobileNet025(nn.Module):
    """Exact RetinaFace MobileNetV1-0.25x (DSConv baseline). Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu'):
        super().__init__()
        self.stage1 = nn.Sequential(       # -> P3/8 (64)
            ConvBNAct(3, 8, k=3, s=2, act=act),
            DSConv(8, 16, s=1, act=act),
            DSConv(16, 32, s=2, act=act),
            DSConv(32, 32, s=1, act=act),
            DSConv(32, 64, s=2, act=act),
            DSConv(64, 64, s=1, act=act),
        )
        self.stage2 = nn.Sequential(       # -> P4/16 (128)
            DSConv(64, 128, s=2, act=act),
            DSConv(128, 128, s=1, act=act),
            DSConv(128, 128, s=1, act=act),
            DSConv(128, 128, s=1, act=act),
            DSConv(128, 128, s=1, act=act),
            DSConv(128, 128, s=1, act=act),
        )
        self.stage3 = nn.Sequential(       # -> P5/32 (256)
            DSConv(128, 256, s=2, act=act),
            DSConv(256, 256, s=1, act=act),
        )

    def forward(self, x: torch.Tensor):
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class ShuffleV2Backbone(nn.Module):
    """ShuffleNetV2 backbone aligned to RetinaFace strides (8, 16, 32). Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu'):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 24, k=3, s=2, act=act),       # P1/2
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # P2/4
        )
        self.stage1 = nn.Sequential(                   # -> P3/8 (64)
            ShuffleV2Block(24, 64, s=2, act=act),
            ShuffleV2Block(64, 64, s=1, act=act),
            ShuffleV2Block(64, 64, s=1, act=act),
            ShuffleV2Block(64, 64, s=1, act=act),
        )
        self.stage2 = nn.Sequential(                   # -> P4/16 (128)
            ShuffleV2Block(64, 128, s=2, act=act),
            *[ShuffleV2Block(128, 128, s=1, act=act) for _ in range(7)],
        )
        self.stage3 = nn.Sequential(                   # -> P5/32 (256)
            ShuffleV2Block(128, 256, s=2, act=act),
            *[ShuffleV2Block(256, 256, s=1, act=act) for _ in range(3)],
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class CSPC3Backbone(nn.Module):
    """CSP / C3 lightweight backbone. Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu'):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 24, k=3, s=2, act=act),       # P1/2
            ConvBNAct(24, 32, k=3, s=2, act=act),      # P2/4
        )
        self.stage1 = nn.Sequential(                   # -> P3/8 (64)
            ConvBNAct(32, 64, k=3, s=2, act=act),
            C3Block(64, 64, n=1, act=act),
        )
        self.stage2 = nn.Sequential(                   # -> P4/16 (128)
            ConvBNAct(64, 128, k=3, s=2, act=act),
            C3Block(128, 128, n=2, act=act),
        )
        self.stage3 = nn.Sequential(                   # -> P5/32 (256)
            ConvBNAct(128, 256, k=3, s=2, act=act),
            C3Block(256, 256, n=1, act=act),
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class MBConvBackbone(nn.Module):
    """Inverted Residual (MBConv) backbone. Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu', fused_shallow: bool = False):
        super().__init__()
        Shallow = FusedMBConv if fused_shallow else MBConv
        self.stem = ConvBNAct(3, 16, k=3, s=2, act=act)       # P1/2
        self.stage1 = nn.Sequential(                           # -> P3/8 (64)
            Shallow(16, 24, s=2, expand_ratio=2, act=act),     # P2/4
            Shallow(24, 24, s=1, expand_ratio=2, act=act),
            Shallow(24, 64, s=2, expand_ratio=3, act=act),     # P3/8
            Shallow(64, 64, s=1, expand_ratio=3, act=act),
        )
        self.stage2 = nn.Sequential(                           # -> P4/16 (128)
            MBConv(64, 128, s=2, expand_ratio=3, use_se=True, act=act),
            MBConv(128, 128, s=1, expand_ratio=3, use_se=True, act=act),
            MBConv(128, 128, s=1, expand_ratio=3, use_se=True, act=act),
        )
        self.stage3 = nn.Sequential(                           # -> P5/32 (256)
            MBConv(128, 256, s=2, expand_ratio=3, use_se=True, act=act),
            MBConv(256, 256, s=1, expand_ratio=3, use_se=True, act=act),
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class RepVGGBackbone(nn.Module):
    """RepVGG multi-branch backbone (fuses into pure 3x3 stack via reparameterize()). Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu'):
        super().__init__()
        self.stem = nn.Sequential(
            RepVGGBlock(3, 24, s=2, act=act),          # P1/2
            RepVGGBlock(24, 32, s=2, act=act),         # P2/4
        )
        self.stage1 = nn.Sequential(                   # -> P3/8 (64)
            RepVGGBlock(32, 64, s=2, act=act),
            RepVGGBlock(64, 64, s=1, act=act),
        )
        self.stage2 = nn.Sequential(                   # -> P4/16 (128)
            RepVGGBlock(64, 128, s=2, act=act),
            RepVGGBlock(128, 128, s=1, act=act),
            RepVGGBlock(128, 128, s=1, act=act),
        )
        self.stage3 = nn.Sequential(                   # -> P5/32 (256)
            RepVGGBlock(128, 256, s=2, act=act),
            RepVGGBlock(256, 256, s=1, act=act),
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class ConvNeXtBNBackbone(nn.Module):
    """Edge-friendly ConvNeXt-BN (7x7 DW) backbone. Out: (64, 128, 256)."""

    out_channels = (64, 128, 256)

    def __init__(self, act: str = 'relu'):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, k=4, s=4, p=0, act=act),  # Patchify 4x4 -> P2/4
            ConvNeXtBlock(32, expand_ratio=3, act=act),
        )
        self.stage1 = nn.Sequential(                   # -> P3/8 (64)
            ConvBNAct(32, 64, k=2, s=2, p=0, act='none'),
            ConvNeXtBlock(64, expand_ratio=3, act=act),
            ConvNeXtBlock(64, expand_ratio=3, act=act),
        )
        self.stage2 = nn.Sequential(                   # -> P4/16 (128)
            ConvBNAct(64, 128, k=2, s=2, p=0, act='none'),
            ConvNeXtBlock(128, expand_ratio=3, act=act),
            ConvNeXtBlock(128, expand_ratio=3, act=act),
            ConvNeXtBlock(128, expand_ratio=3, act=act),
        )
        self.stage3 = nn.Sequential(                   # -> P5/32 (256)
            ConvBNAct(128, 256, k=2, s=2, p=0, act='none'),
            ConvNeXtBlock(256, expand_ratio=3, act=act),
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


class ResNet50Backbone(nn.Module):
    """Standard torchvision ResNet50 Bottleneck reference ceiling. Out: (512, 1024, 2048)."""

    out_channels = (512, 1024, 2048)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)  # P2/4
        self.stage1 = m.layer2   # P3/8  (512)
        self.stage2 = m.layer3   # P4/16 (1024)
        self.stage3 = m.layer4   # P5/32 (2048)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return c3, c4, c5


BACKBONES = (
    'mobilenet025',
    'shufflev2',
    'csp_c3',
    'mbconv',
    'fused_mbconv',
    'repvgg',
    'convnext',
    'resnet50',
)


def build_backbone(name: str, act: str = 'relu', pretrained: bool = False) -> nn.Module:
    name = name.lower()
    if name == 'mobilenet025':
        return MobileNet025(act=act)
    if name == 'shufflev2':
        return ShuffleV2Backbone(act=act)
    if name == 'csp_c3':
        return CSPC3Backbone(act=act)
    if name == 'mbconv':
        return MBConvBackbone(act=act, fused_shallow=False)
    if name == 'fused_mbconv':
        return MBConvBackbone(act=act, fused_shallow=True)
    if name == 'repvgg':
        return RepVGGBackbone(act=act)
    if name == 'convnext':
        return ConvNeXtBNBackbone(act=act)
    if name == 'resnet50':
        return ResNet50Backbone(pretrained=pretrained)
    raise ValueError(f'Unknown backbone: {name}. Choose from {BACKBONES}')
