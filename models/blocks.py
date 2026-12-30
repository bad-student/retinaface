"""Pure-PyTorch library of convolutional blocks for side-by-side face ablation studies.

Every block is written cleanly with explicit tensor shapes and zero config magic:
  1. ConvBNAct       : Standard Conv -> BN -> Act
  2. DSConv          : Depthwise Separable Conv (MobileNetV1)
  3. Bottleneck      : Standard Residual Bottleneck (ResNet)
  4. MBConv          : Inverted Residual + Linear Bottleneck (+ optional SE)
  5. FusedMBConv     : Shallow-layer fast Fused-MBConv (EfficientNetV2)
  6. ShuffleV2Block  : Channel Split + DW + Channel Shuffle (ShuffleNetV2)
  7. C3Block         : Cross-Stage Partial block (YOLOv5)
  8. C2fBlock        : Multi-gradient split & concat block (YOLOv8)
  9. RepVGGBlock     : Multi-branch train -> fused single 3x3 deploy (RepVGG)
 10. ConvNeXtBlock   : Large-kernel 7x7 DW block (edge-friendly BN by default)
 11. CoordAtt        : Coordinate Attention (CA)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_act(name: str = 'relu') -> nn.Module:
    name = name.lower()
    if name == 'relu':
        return nn.ReLU(inplace=True)
    if name == 'relu6':
        return nn.ReLU6(inplace=True)
    if name == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    if name == 'silu':
        return nn.SiLU(inplace=True)
    if name == 'gelu':
        return nn.GELU()
    if name in ('none', 'identity', ''):
        return nn.Identity()
    raise ValueError(f'Unknown activation: {name}')


def fuse_conv_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d):
    """Merge a BatchNorm2d layer into a conv weight tensor -> (fused_weight, fused_bias)."""
    std = (bn.running_var + bn.eps).sqrt()
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    fused_w = kernel * scale
    fused_b = bn.bias - bn.running_mean * bn.weight / std
    return fused_w, fused_b


# ---------------------------------------------------------------------------
# 1. Standard Conv-BN-Act
# ---------------------------------------------------------------------------
class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p=None, g: int = 1, act: str = 'relu'):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# 2. Depthwise Separable Conv (MobileNetV1)
# ---------------------------------------------------------------------------
class DSConv(nn.Module):
    """3x3 Depthwise Conv (BN+Act) -> 1x1 Pointwise Conv (BN+Act)."""

    def __init__(self, c1: int, c2: int, s: int = 1, act: str = 'relu'):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k=3, s=s, g=c1, act=act)
        self.pw = ConvBNAct(c1, c2, k=1, s=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


# ---------------------------------------------------------------------------
# 3. Standard Residual Bottleneck (ResNet)
# ---------------------------------------------------------------------------
class Bottleneck(nn.Module):
    """1x1 reduce -> 3x3 conv -> 1x1 expand + shortcut -> Act.

    Reference implementation only: no backbone in this project uses it (the ablations rely on
    the lightweight blocks below). Kept as a readable baseline for side-by-side study.
    """

    def __init__(self, c1: int, c2: int, s: int = 1, reduction: int = 2, act: str = 'relu'):
        super().__init__()
        mid = max(c2 // reduction, 16)
        self.cv1 = ConvBNAct(c1, mid, k=1, s=1, act=act)
        self.cv2 = ConvBNAct(mid, mid, k=3, s=s, act=act)
        self.cv3 = ConvBNAct(mid, c2, k=1, s=1, act='none')
        self.shortcut = (
            nn.Identity() if (s == 1 and c1 == c2)
            else ConvBNAct(c1, c2, k=1, s=s, act='none')
        )
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


# ---------------------------------------------------------------------------
# Lightweight SE Attention (used optionally inside MBConv / FusedMBConv)
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, c: int, reduction: int = 4, act: str = 'relu'):
        super().__init__()
        mid = max(c // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(c, mid, 1)
        self.act = make_act(act)
        self.fc2 = nn.Conv2d(mid, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(self.act(self.fc1(self.pool(x)))))
        return x * w


# ---------------------------------------------------------------------------
# 4. MBConv (MobileNetV2 / EfficientNet Inverted Residual)
# ---------------------------------------------------------------------------
class MBConv(nn.Module):
    """1x1 expand -> 3x3 DW -> (SE) -> 1x1 linear project (NO activation!) + Add."""

    def __init__(self, c1: int, c2: int, s: int = 1, expand_ratio: int = 4, use_se: bool = False, act: str = 'relu'):
        super().__init__()
        mid = c1 * expand_ratio
        self.use_res = (s == 1 and c1 == c2)
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(c1, mid, k=1, s=1, act=act))
        layers.append(ConvBNAct(mid, mid, k=3, s=s, g=mid, act=act))
        if use_se:
            layers.append(SEBlock(mid, act=act))
        layers.append(ConvBNAct(mid, c2, k=1, s=1, act='none'))  # Linear bottleneck
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


# ---------------------------------------------------------------------------
# 5. Fused-MBConv (EfficientNetV2 — fast for shallow high-res layers)
# ---------------------------------------------------------------------------
class FusedMBConv(nn.Module):
    """3x3 standard conv expand -> (SE) -> 1x1 linear project + Add."""

    def __init__(self, c1: int, c2: int, s: int = 1, expand_ratio: int = 4, use_se: bool = False, act: str = 'relu'):
        super().__init__()
        mid = c1 * expand_ratio
        self.use_res = (s == 1 and c1 == c2)
        if expand_ratio == 1:
            self.block = ConvBNAct(c1, c2, k=3, s=s, act=act)
        else:
            layers = [ConvBNAct(c1, mid, k=3, s=s, act=act)]
            if use_se:
                layers.append(SEBlock(mid, act=act))
            layers.append(ConvBNAct(mid, c2, k=1, s=1, act='none'))
            self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


# ---------------------------------------------------------------------------
# 6. ShuffleNetV2 Unit
# ---------------------------------------------------------------------------
def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    b, c, h, w = x.shape
    x = x.reshape(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.reshape(b, c, h, w)


class ShuffleV2Block(nn.Module):
    """s=1: Channel split -> [identity | 1x1 -> 3x3 DW -> 1x1] -> Concat -> Shuffle.
    s=2: [3x3 DW -> 1x1 | 1x1 -> 3x3 DW -> 1x1] -> Concat -> Shuffle.
    """

    def __init__(self, c1: int, c2: int, s: int = 1, act: str = 'relu'):
        super().__init__()
        self.s = s
        half = c2 // 2
        assert s in (1, 2)
        assert s == 2 or c1 == c2, 'ShuffleV2Block with s=1 requires c1 == c2'

        if s == 2:
            self.branch1 = nn.Sequential(
                ConvBNAct(c1, c1, k=3, s=2, g=c1, act='none'),
                ConvBNAct(c1, half, k=1, s=1, act=act),
            )
            b2_in = c1
        else:
            self.branch1 = nn.Identity()
            b2_in = half

        self.branch2 = nn.Sequential(
            ConvBNAct(b2_in, half, k=1, s=1, act=act),
            ConvBNAct(half, half, k=3, s=s, g=half, act='none'),
            ConvBNAct(half, half, k=1, s=1, act=act),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.s == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return channel_shuffle(out, 2)


# ---------------------------------------------------------------------------
# 7. C3 Block (CSP / YOLOv5) & 8. C2f Block (YOLOv8 multi-gradient split)
# ---------------------------------------------------------------------------
class SimpleResidual(nn.Module):
    def __init__(self, c: int, shortcut: bool = True, act: str = 'relu'):
        super().__init__()
        self.cv1 = ConvBNAct(c, c, k=1, s=1, act=act)
        self.cv2 = ConvBNAct(c, c, k=3, s=1, act=act)
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.shortcut else out


class C3Block(nn.Module):
    """CSP split into 2 branches -> n residuals on branch 1 -> Concat -> 1x1."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, act: str = 'relu'):
        super().__init__()
        mid = c2 // 2
        self.cv1 = ConvBNAct(c1, mid, k=1, s=1, act=act)
        self.cv2 = ConvBNAct(c1, mid, k=1, s=1, act=act)
        self.m = nn.Sequential(*[SimpleResidual(mid, shortcut=shortcut, act=act) for _ in range(n)])
        self.cv3 = ConvBNAct(mid * 2, c2, k=1, s=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class C2fBlock(nn.Module):
    """YOLOv8 C2f: 1x1 -> split -> cascade n bottlenecks -> concat ALL intermediate tensors -> 1x1."""

    def __init__(self, c1: int, c2: int, n: int = 2, shortcut: bool = True, act: str = 'relu'):
        super().__init__()
        self.mid = c2 // 2
        self.cv1 = ConvBNAct(c1, self.mid * 2, k=1, s=1, act=act)
        self.m = nn.ModuleList([SimpleResidual(self.mid, shortcut=shortcut, act=act) for _ in range(n)])
        self.cv2 = ConvBNAct(self.mid * (2 + n), c2, k=1, s=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            y.append(block(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


# ---------------------------------------------------------------------------
# 9. RepVGG Block (Multi-branch train -> fused single 3x3 deploy)
# ---------------------------------------------------------------------------
class RepVGGBlock(nn.Module):
    """Train: 3x3 ConvBN + 1x1 ConvBN + Identity BN -> Act.
    Deploy (after reparameterize()): single 3x3 Conv2d(bias=True) -> Act.
    """

    def __init__(self, c1: int, c2: int, s: int = 1, act: str = 'relu'):
        super().__init__()
        self.c1, self.c2, self.s = c1, c2, s
        self.branch3 = ConvBNAct(c1, c2, k=3, s=s, act='none')
        self.branch1 = ConvBNAct(c1, c2, k=1, s=s, act='none')
        self.branch_id = nn.BatchNorm2d(c1) if (c1 == c2 and s == 1) else None
        self.act = make_act(act)
        self.deployed = False
        self.fused_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.fused_conv(x))
        out = self.branch3(x) + self.branch1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)

    @torch.no_grad()
    def reparameterize(self):
        if self.deployed:
            return
        assert not self.training, 'Call model.eval() before RepVGGBlock.reparameterize()'
        k3, b3 = fuse_conv_bn(self.branch3.conv.weight, self.branch3.bn)
        k1, b1 = fuse_conv_bn(F.pad(self.branch1.conv.weight, [1, 1, 1, 1]), self.branch1.bn)
        k, b = k3 + k1, b3 + b1
        if self.branch_id is not None:
            k_id = torch.zeros_like(k3)
            idx = torch.arange(self.c1, device=k3.device)
            k_id[idx, idx, 1, 1] = 1.0
            ki, bi = fuse_conv_bn(k_id, self.branch_id)
            k, b = k + ki, b + bi

        self.fused_conv = nn.Conv2d(
            self.c1, self.c2, kernel_size=3, stride=self.s, padding=1, bias=True
        ).to(device=k.device, dtype=k.dtype)
        self.fused_conv.weight.copy_(k)
        self.fused_conv.bias.copy_(b)
        del self.branch3, self.branch1
        self.branch_id = None
        self.deployed = True


# ---------------------------------------------------------------------------
# 10. ConvNeXt Block (7x7 DW — edge-friendly BN version by default)
# ---------------------------------------------------------------------------
class ConvNeXtBlock(nn.Module):
    """7x7 DW -> BN (edge-friendly replacement for LN) -> 1x1 expand(x4) -> Act -> 1x1 project + Add."""

    def __init__(self, c: int, expand_ratio: int = 4, act: str = 'relu'):
        super().__init__()
        mid = c * expand_ratio
        self.dw = nn.Conv2d(c, c, kernel_size=7, stride=1, padding=3, groups=c, bias=False)
        self.norm = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, mid, kernel_size=1)
        self.act = make_act(act)
        self.pw2 = nn.Conv2d(mid, c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + out


# ---------------------------------------------------------------------------
# 11. Coordinate Attention (CA) — preserves X/Y spatial coordinates for faces
# ---------------------------------------------------------------------------
class CoordAtt(nn.Module):
    def __init__(self, c: int, reduction: int = 8, act: str = 'relu'):
        super().__init__()
        mid = max(8, c // reduction)
        self.conv1 = ConvBNAct(c, mid, k=1, s=1, act=act)
        self.conv_h = nn.Conv2d(mid, c, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                    # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)
        y = self.conv1(torch.cat([x_h, x_w], dim=2))         # (B, mid, H+W, 1)
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                        # (B, mid, 1, W)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w
