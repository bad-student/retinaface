"""Pluggable FPN / SSH / C2f / CA Necks for RetinaFace."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import C2fBlock, ConvBNAct, CoordAtt, make_act


class SSH(nn.Module):
    """Single Stage Headless context module (parallel 3x3, 5x5, 7x7 receptive fields)."""

    def __init__(self, in_ch: int, out_ch: int, act: str = 'relu'):
        super().__init__()
        assert out_ch % 4 == 0
        self.conv3x3 = ConvBNAct(in_ch, out_ch // 2, k=3, s=1, act='none')
        self.conv5x5_1 = ConvBNAct(in_ch, out_ch // 4, k=3, s=1, act=act)
        self.conv5x5_2 = ConvBNAct(out_ch // 4, out_ch // 4, k=3, s=1, act='none')
        self.conv7x7_2 = ConvBNAct(out_ch // 4, out_ch // 4, k=3, s=1, act=act)
        self.conv7x7_3 = ConvBNAct(out_ch // 4, out_ch // 4, k=3, s=1, act='none')
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b3 = self.conv3x3(x)
        b5_1 = self.conv5x5_1(x)
        b5 = self.conv5x5_2(b5_1)
        b7 = self.conv7x7_3(self.conv7x7_2(b5_1))
        return self.act(torch.cat([b3, b5, b7], dim=1))


class FPNNeck(nn.Module):
    """Top-down FPN + selectable per-scale context block (SSH / C2f / SSH+CA)."""

    def __init__(self, in_channels, out_ch: int = 64, mode: str = 'fpn_ssh', act: str = 'relu'):
        super().__init__()
        c3, c4, c5 = in_channels
        self.lat3 = ConvBNAct(c3, out_ch, k=1, s=1, act=act)
        self.lat4 = ConvBNAct(c4, out_ch, k=1, s=1, act=act)
        self.lat5 = ConvBNAct(c5, out_ch, k=1, s=1, act=act)
        self.merge4 = ConvBNAct(out_ch, out_ch, k=3, s=1, act=act)
        self.merge3 = ConvBNAct(out_ch, out_ch, k=3, s=1, act=act)

        def _make_ctx():
            if mode == 'fpn_ssh':
                return SSH(out_ch, out_ch, act=act)
            if mode == 'fpn_c2f':
                return C2fBlock(out_ch, out_ch, n=2, shortcut=True, act=act)
            if mode == 'fpn_ssh_ca':
                return nn.Sequential(SSH(out_ch, out_ch, act=act), CoordAtt(out_ch, act=act))
            raise ValueError(f'Unknown neck mode: {mode}')

        self.ctx3 = _make_ctx()
        self.ctx4 = _make_ctx()
        self.ctx5 = _make_ctx()

    def forward(self, feats):
        c3, c4, c5 = feats
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest')
        p4 = self.merge4(p4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest')
        p3 = self.merge3(p3)
        return self.ctx3(p3), self.ctx4(p4), self.ctx5(p5)


NECKS = ('fpn_ssh', 'fpn_c2f', 'fpn_ssh_ca')


def build_neck(name: str, in_channels, out_ch: int = 64, act: str = 'relu') -> nn.Module:
    return FPNNeck(in_channels, out_ch=out_ch, mode=name.lower(), act=act)
