"""Box / 5-landmark encoding, decoding, IoU matching, and NMS utilities (PyTorch 2.x clean)."""

import numpy as np
import torch


def point_form(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [cx, cy, w, h] -> [x1, y1, x2, y2]."""
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), dim=1)


def center_size(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [x1, y1, x2, y2] -> [cx, cy, w, h]."""
    return torch.cat(((boxes[:, 2:] + boxes[:, :2]) / 2, boxes[:, 2:] - boxes[:, :2]), dim=1)


def intersect(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:
    A, B = box_a.size(0), box_b.size(0)
    max_xy = torch.min(box_a[:, 2:].unsqueeze(1).expand(A, B, 2), box_b[:, 2:].unsqueeze(0).expand(A, B, 2))
    min_xy = torch.max(box_a[:, :2].unsqueeze(1).expand(A, B, 2), box_b[:, :2].unsqueeze(0).expand(A, B, 2))
    inter = torch.clamp(max_xy - min_xy, min=0.0)
    return inter[:, :, 0] * inter[:, :, 1]


def jaccard(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:
    inter = intersect(box_a, box_b)
    area_a = ((box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])).unsqueeze(1).expand_as(inter)
    area_b = ((box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])).unsqueeze(0).expand_as(inter)
    union = area_a + area_b - inter
    return inter / union.clamp(min=1e-6)


def encode(matched: torch.Tensor, priors: torch.Tensor, variances=(0.1, 0.2)) -> torch.Tensor:
    g_cxcy = (matched[:, :2] + matched[:, 2:]) / 2 - priors[:, :2]
    g_cxcy /= variances[0] * priors[:, 2:]
    g_wh = (matched[:, 2:] - matched[:, :2]) / priors[:, 2:]
    g_wh = torch.log(g_wh.clamp(min=1e-6)) / variances[1]
    return torch.cat([g_cxcy, g_wh], dim=1)


def encode_landm(matched: torch.Tensor, priors: torch.Tensor, variances=(0.1, 0.2)) -> torch.Tensor:
    matched = matched.reshape(matched.size(0), 5, 2)
    priors_cx = priors[:, 0:1].unsqueeze(1).expand(matched.size(0), 5, 1)
    priors_cy = priors[:, 1:2].unsqueeze(1).expand(matched.size(0), 5, 1)
    priors_w = priors[:, 2:3].unsqueeze(1).expand(matched.size(0), 5, 1)
    priors_h = priors[:, 3:4].unsqueeze(1).expand(matched.size(0), 5, 1)
    priors_xy = torch.cat([priors_cx, priors_cy], dim=2)
    priors_wh = torch.cat([priors_w, priors_h], dim=2)
    g = (matched - priors_xy) / (variances[0] * priors_wh)
    return g.reshape(g.size(0), 10)


def decode(loc: torch.Tensor, priors: torch.Tensor, variances=(0.1, 0.2)) -> torch.Tensor:
    boxes = torch.cat((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * torch.exp(loc[:, 2:] * variances[1]),
    ), dim=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def decode_landm(pre: torch.Tensor, priors: torch.Tensor, variances=(0.1, 0.2)) -> torch.Tensor:
    pre = pre.reshape(pre.size(0), 5, 2)
    p_xy = priors[:, :2].unsqueeze(1)
    p_wh = priors[:, 2:].unsqueeze(1)
    landms = p_xy + pre * variances[0] * p_wh
    return landms.reshape(landms.size(0), 10)


def match(threshold, truths, priors, variances, labels, landms, loc_t, conf_t, landm_t, idx):
    """Match each prior box with the ground truth box of highest IoU."""
    overlaps = jaccard(truths, point_form(priors))  # (num_objs, num_priors)
    best_prior_overlap, best_prior_idx = overlaps.max(dim=1)
    best_truth_overlap, best_truth_idx = overlaps.max(dim=0)

    valid_gt = best_prior_overlap > 0.2
    best_prior_idx_filt = best_prior_idx[valid_gt]
    if best_prior_idx_filt.numel() == 0:
        loc_t[idx] = 0
        conf_t[idx] = 0
        landm_t[idx] = 0
        return

    best_truth_overlap.index_fill_(0, best_prior_idx_filt, 2.0)
    gt_indices = torch.arange(truths.size(0), device=truths.device)[valid_gt]
    best_truth_idx[best_prior_idx_filt] = gt_indices

    matches = truths[best_truth_idx]            # (num_priors, 4)
    conf = labels[best_truth_idx].clone()       # +1 (with landm) or -1 (no landm)
    conf[best_truth_overlap < threshold] = 0    # background

    loc_t[idx] = encode(matches, priors, variances)
    conf_t[idx] = conf
    landm_t[idx] = encode_landm(landms[best_truth_idx], priors, variances)


def log_sum_exp(x: torch.Tensor) -> torch.Tensor:
    x_max = x.detach().max()
    return torch.log(torch.sum(torch.exp(x - x_max), dim=1, keepdim=True)) + x_max


def py_cpu_nms(dets: np.ndarray, thresh: float) -> list:
    """Pure-Python/NumPy NMS on dets with columns [x1, y1, x2, y2, score]."""
    if len(dets) == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep
