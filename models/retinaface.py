"""Pure-PyTorch RetinaFace detector (zero YAML, crystal-clear forward pass)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_backbone
from .blocks import RepVGGBlock
from .neck import build_neck


class _Head(nn.Module):
    """Per-scale 1x1 prediction head reshaping (B, A*D, H, W) -> (B, H*W*A, D)."""

    def __init__(self, in_ch: int, num_anchors: int, out_dim: int):
        super().__init__()
        self.out_dim = out_dim
        self.conv = nn.Conv2d(in_ch, num_anchors * out_dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x).permute(0, 2, 3, 1).contiguous()
        return out.reshape(out.shape[0], -1, self.out_dim)


class RetinaFace(nn.Module):
    """Full RetinaFace detector: Backbone -> Neck (FPN+SSH/C2f/CA) -> 3 Heads (Bbox/Cls/5-Landmarks)."""

    def __init__(
        self,
        backbone: str = 'mobilenet025',
        neck: str = 'fpn_ssh',
        act: str = 'relu',
        fpn_channels: int = None,
        num_anchors: int = 2,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.neck_name = neck
        self.act_name = act
        self.backbone = build_backbone(backbone, act=act, pretrained=pretrained_backbone)
        if fpn_channels is None:
            fpn_channels = 256 if backbone == 'resnet50' else 64
        self.fpn_channels = fpn_channels

        self.neck = build_neck(neck, self.backbone.out_channels, out_ch=fpn_channels, act=act)

        self.cls_heads = nn.ModuleList([_Head(fpn_channels, num_anchors, 2) for _ in range(3)])
        self.bbox_heads = nn.ModuleList([_Head(fpn_channels, num_anchors, 4) for _ in range(3)])
        self.landm_heads = nn.ModuleList([_Head(fpn_channels, num_anchors, 10) for _ in range(3)])

    def forward(self, x: torch.Tensor):
        # 1. Extract multi-scale features: P3/8, P4/16, P5/32
        c3, c4, c5 = self.backbone(x)

        # 2. Fuse & enrich context: (P3, P4, P5) each with self.fpn_channels
        feats = self.neck((c3, c4, c5))

        # 3. Dense predictions across all 3 scales
        bbox_reg = torch.cat([head(f) for head, f in zip(self.bbox_heads, feats)], dim=1)    # (B, N, 4)
        cls_out = torch.cat([head(f) for head, f in zip(self.cls_heads, feats)], dim=1)      # (B, N, 2)
        landm_reg = torch.cat([head(f) for head, f in zip(self.landm_heads, feats)], dim=1)  # (B, N, 10)

        if self.training:
            return bbox_reg, cls_out, landm_reg
        return bbox_reg, F.softmax(cls_out, dim=-1), landm_reg

    @torch.no_grad()
    def reparameterize(self) -> int:
        """Fuse all RepVGGBlock modules in-place for deployment. Returns count of fused blocks."""
        count = 0
        for m in self.modules():
            if isinstance(m, RepVGGBlock) and not m.deployed:
                m.reparameterize()
                count += 1
        return count
