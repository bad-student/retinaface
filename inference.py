"""Shared inference pipeline: letterbox -> model -> decode -> NMS -> WIDER FACE txt/AP.

train.py (in-training validation), eval_widerface.py and detect.py all go through this
module, so training / evaluation / visualization can never drift apart.
"""

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from data import preprocess_image
from layers import PriorBox, decode, decode_landm, nms
from models import RetinaFace

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / 'widerface_evaluate'
GT_DIR = EVAL_DIR / 'ground_truth'
PAD_VALUE = (104, 117, 123)


def letterbox(img_bgr: np.ndarray, img_size: int = 640):
    """Scale the longest side to `img_size` (0 = keep original) and pad to a multiple of 32.

    Returns (canvas, (h0, w0, nh, nw)): original size (h0, w0) and the size (nh, nw) of the
    image content inside the padded canvas. Aspect ratio is preserved, padding is filled
    with the ImageNet mean colour used during training.
    """
    h0, w0 = img_bgr.shape[:2]
    if img_size > 0:
        scale = img_size / max(h0, w0)
        nh, nw = max(32, int(round(h0 * scale))), max(32, int(round(w0 * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        nh, nw = h0, w0
        resized = img_bgr
    ph, pw = (32 - nh % 32) % 32, (32 - nw % 32) % 32
    canvas = np.full((nh + ph, nw + pw, 3), PAD_VALUE, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, (h0, w0, nh, nw)


def detect(
    model,
    img_bgr: np.ndarray,
    device: torch.device,
    img_size: int = 640,
    conf_thresh: float = 0.02,
    nms_thresh: float = 0.4,
    prior_cache: dict = None,
    top_k: int = 5000,
    keep_top_k: int = 750,
    want_landmarks: bool = False,
):
    """Detect faces in one BGR image.

    Returns (dets, landms) where dets is (N, 5) = [x1, y1, x2, y2, score] in original image
    pixels and landms is (N, 10) or None when want_landmarks is False.
    """
    canvas, (h0, w0, nh, nw) = letterbox(img_bgr, img_size)
    im_h, im_w = canvas.shape[:2]

    if prior_cache is not None:
        key = (im_h, im_w)
        priors = prior_cache.get(key)
        if priors is None:
            priors = PriorBox(image_size=(im_h, im_w)).forward().to(device)
            prior_cache[key] = priors
    else:
        priors = PriorBox(image_size=(im_h, im_w)).forward().to(device)

    x = torch.from_numpy(preprocess_image(canvas)).unsqueeze(0).to(device)
    with torch.no_grad():
        loc, conf, landm = model(x)

    # decode() returns coordinates normalised over the padded canvas, so convert to canvas
    # pixels (x * im_w) and then undo the letterbox scaling (x * w0 / nw).
    sx, sy = im_w * (w0 / nw), im_h * (h0 / nh)
    boxes = decode(loc.squeeze(0), priors).cpu().numpy() * np.array([sx, sy, sx, sy], dtype=np.float32)
    scores = conf.squeeze(0)[:, 1].cpu().numpy()

    inds = np.where(scores > conf_thresh)[0]
    if inds.size == 0:
        empty_landms = np.zeros((0, 10), dtype=np.float32) if want_landmarks else None
        return np.zeros((0, 5), dtype=np.float32), empty_landms

    landms = None
    if want_landmarks:
        landms = decode_landm(landm.squeeze(0), priors).cpu().numpy() * np.array([sx, sy] * 5, dtype=np.float32)
        landms = landms[inds]

    boxes, scores = boxes[inds], scores[inds]
    order = scores.argsort()[::-1][:top_k]
    boxes, scores = boxes[order], scores[order]
    if landms is not None:
        landms = landms[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32)
    keep = nms(dets, nms_thresh)[:keep_top_k]
    dets = dets[keep]
    dets[:, [0, 2]] = np.clip(dets[:, [0, 2]], 0, w0)
    dets[:, [1, 3]] = np.clip(dets[:, [1, 3]], 0, h0)
    if landms is not None:
        landms = landms[keep]
    return dets, landms


def load_model_from_ckpt(weights_path: str, device: torch.device, fuse_repvgg: bool = True):
    """Rebuild the model described by a checkpoint, load its weights and optionally fuse RepVGG."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = RetinaFace(
        backbone=ckpt['backbone'],
        neck=ckpt['neck'],
        act=ckpt['act'],
        fpn_channels=ckpt.get('fpn_channels'),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    if fuse_repvgg:
        n_fused = model.reparameterize()
        if n_fused:
            print(f'[Infer] Reparameterized {n_fused} RepVGGBlock layers')
    return model, ckpt


def predict_widerface_dir(
    model,
    images_dir: str,
    out_dir: str,
    device: torch.device,
    img_size: int = 640,
    conf_thresh: float = 0.02,
    nms_thresh: float = 0.4,
    desc: str = 'WIDER FACE',
) -> int:
    """Run inference over `<images_dir>/<event>/*.jpg` and write WIDER FACE prediction txt files."""
    img_paths = sorted(glob.glob(os.path.join(images_dir, '*', '*.jpg')))
    if not img_paths:
        raise FileNotFoundError(f'No WIDER FACE images found under {images_dir}/*/*.jpg')

    prior_cache = {}
    for img_path in tqdm(img_paths, desc=desc):
        img = cv2.imread(img_path)
        if img is None:
            continue
        dets, _ = detect(model, img, device, img_size, conf_thresh, nms_thresh, prior_cache)
        event = os.path.basename(os.path.dirname(img_path))
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(out_dir, event, f'{stem}.txt')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(f'{stem}\n{len(dets)}\n')
            for b in dets:
                w, h = b[2] - b[0], b[3] - b[1]
                f.write(f'{int(round(b[0]))} {int(round(b[1]))} {int(round(w))} {int(round(h))} {b[4]:.6f}\n')
    return len(img_paths)


def evaluate_widerface_ap(pred_dir, gt_dir=None) -> tuple:
    """Official WIDER FACE Easy / Medium / Hard AP (in percent) for a prediction directory."""
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    from evaluation import evaluation

    aps = evaluation(str(pred_dir), str(gt_dir or GT_DIR))
    return tuple(float(a) * 100.0 for a in aps)
