"""RetinaFace MultiBoxLoss (OHEM 7:1 + SmoothL1 bbox + SmoothL1/Wing 5-landmark)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_utils import log_sum_exp, match


def wing_loss(pred: torch.Tensor, target: torch.Tensor, w: float = 1.0, eps: float = 0.2) -> torch.Tensor:
    """WingLoss tuned for variance-encoded landmark offsets (variances[0]=0.1, typical diff in [0, 3])."""
    c = w - w * math.log(1.0 + w / eps)
    diff = (pred - target).abs()
    loss = torch.where(diff < w, w * torch.log(1.0 + diff / eps), diff - c)
    return loss.sum()


class MultiBoxLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        overlap_thresh: float = 0.35,
        neg_pos: int = 7,
        variances=(0.1, 0.2),
        landm_loss_type: str = 'smooth_l1',
        match_min_overlap: float = 0.2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.threshold = overlap_thresh
        self.negpos_ratio = neg_pos
        self.variances = variances
        self.landm_loss_type = landm_loss_type
        # Must stay <= overlap_thresh, see box_utils.match().
        if match_min_overlap > overlap_thresh:
            raise ValueError(
                f'match_min_overlap ({match_min_overlap}) must be <= overlap_thresh ({overlap_thresh})'
            )
        self.match_min_overlap = match_min_overlap

    def forward(self, predictions, priors: torch.Tensor, targets):
        # Compute loss strictly in FP32 to avoid FP16 AMP overflow in exp/log_sum_exp
        loc_data = predictions[0].float()
        conf_data = predictions[1].float()
        landm_data = predictions[2].float()

        device = loc_data.device
        priors = priors.to(device=device, dtype=torch.float32)
        num = loc_data.size(0)
        num_priors = priors.size(0)

        loc_t = torch.zeros((num, num_priors, 4), dtype=torch.float32, device=device)
        landm_t = torch.zeros((num, num_priors, 10), dtype=torch.float32, device=device)
        conf_t = torch.zeros((num, num_priors), dtype=torch.long, device=device)

        for idx in range(num):
            if targets[idx].numel() == 0:
                continue
            t = targets[idx].to(device=device, dtype=torch.float32)
            truths = t[:, :4]
            labels = t[:, -1].long()
            landms = t[:, 4:14]
            match(self.threshold, truths, priors, self.variances, labels, landms,
                  loc_t, conf_t, landm_t, idx, min_overlap=self.match_min_overlap)

        # 1. Landmark loss (only on faces that have valid 5-point annotations: conf_t > 0)
        pos1 = conf_t > 0
        num_pos_landm = pos1.long().sum(dim=1, keepdim=True)
        n1 = max(float(num_pos_landm.sum().item()), 1.0)
        if pos1.any():
            landm_p = landm_data[pos1]
            landm_gt = landm_t[pos1]
            if self.landm_loss_type == 'wing':
                loss_landm = wing_loss(landm_p, landm_gt) / n1
            else:
                loss_landm = F.smooth_l1_loss(landm_p, landm_gt, reduction='sum') / n1
        else:
            loss_landm = loc_data.sum() * 0.0

        # 2. BBox localization loss (all positive faces: conf_t != 0)
        pos = conf_t != 0
        conf_t_cls = conf_t.clone()
        conf_t_cls[pos] = 1
        num_pos = pos.long().sum(dim=1, keepdim=True)
        n = max(float(num_pos.sum().item()), 1.0)

        if pos.any():
            loss_l = F.smooth_l1_loss(loc_data[pos], loc_t[pos], reduction='sum') / n
        else:
            loss_l = loc_data.sum() * 0.0

        # 3. Online Hard Example Mining (OHEM 7:1 negative-to-positive ratio)
        with torch.no_grad():
            batch_conf = conf_data.reshape(-1, self.num_classes)
            loss_c = log_sum_exp(batch_conf) - batch_conf.gather(1, conf_t_cls.reshape(-1, 1))
            loss_c = loss_c.reshape(num, num_priors)
            loss_c[pos] = 0.0

            _, loss_idx = loss_c.sort(dim=1, descending=True)
            _, idx_rank = loss_idx.sort(dim=1)
            num_neg = torch.clamp(self.negpos_ratio * num_pos, max=num_priors - 1)
            neg = idx_rank < num_neg.expand_as(idx_rank)

        conf_mask = pos | neg
        if conf_mask.any():
            conf_p = conf_data[conf_mask]
            targets_weighted = conf_t_cls[conf_mask]
            loss_c = F.cross_entropy(conf_p, targets_weighted, reduction='sum') / n
        else:
            loss_c = conf_data.sum() * 0.0

        return loss_l, loss_c, loss_landm
