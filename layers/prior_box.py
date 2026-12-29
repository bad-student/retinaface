"""RetinaFace PriorBox anchor generator for P3/8, P4/16, P5/32."""

from itertools import product
from math import ceil

import torch


class PriorBox:
    def __init__(
        self,
        image_size=(640, 640),
        min_sizes=((16, 32), (64, 128), (256, 512)),
        steps=(8, 16, 32),
        clip: bool = False,
    ):
        self.image_size = image_size  # (H, W)
        self.min_sizes = min_sizes
        self.steps = steps
        self.clip = clip
        self.feature_maps = [[ceil(image_size[0] / s), ceil(image_size[1] / s)] for s in steps]

    def forward(self) -> torch.Tensor:
        anchors = []
        img_h, img_w = self.image_size
        for k, (fm_h, fm_w) in enumerate(self.feature_maps):
            min_sizes = self.min_sizes[k]
            step = self.steps[k]
            for i, j in product(range(fm_h), range(fm_w)):
                cx = (j + 0.5) * step / img_w
                cy = (i + 0.5) * step / img_h
                for min_size in min_sizes:
                    s_kx = min_size / img_w
                    s_ky = min_size / img_h
                    anchors.append([cx, cy, s_kx, s_ky])
        out = torch.tensor(anchors, dtype=torch.float32)
        if self.clip:
            out.clamp_(0.0, 1.0)
        return out
