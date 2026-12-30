"""Run WIDER FACE validation inference and compute official Easy / Medium / Hard AP.

Usage:
    python3 eval_widerface.py --weights runs/A1_dsconv/weights/best.pt --img-size 640 --save-json runs/A1_dsconv/metrics.json
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from data import preprocess_image
from layers import PriorBox, decode, decode_landm, py_cpu_nms
from models import RetinaFace

ROOT = Path(__file__).resolve().parent


def load_model_from_ckpt(weights_path: str, device: torch.device, fuse_repvgg: bool = True):
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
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
            print(f'[Eval] Reparameterized {n_fused} RepVGGBlock layers')
    return model, ckpt


def infer_image(model, img_bgr, img_size: int, device: torch.device, conf_thresh: float, nms_thresh: float, prior_cache: dict):
    h0, w0 = img_bgr.shape[:2]
    if img_size > 0:
        scale = img_size / max(h0, w0)
        nh, nw = max(32, int(round(h0 * scale))), max(32, int(round(w0 * scale)))
        # Pad to multiple of 32 for stride-32 FPN alignment
        ph = (32 - nh % 32) % 32
        pw = (32 - nw % 32) % 32
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((nh + ph, nw + pw, 3), (104, 117, 123), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        im_h, im_w = canvas.shape[:2]
        x = torch.from_numpy(preprocess_image(canvas)).unsqueeze(0).to(device)
        sx, sy = im_w * (w0 / nw), im_h * (h0 / nh)
        scale_box = np.array([sx, sy, sx, sy], dtype=np.float32)
    else:
        ph = (32 - h0 % 32) % 32
        pw = (32 - w0 % 32) % 32
        canvas = np.full((h0 + ph, w0 + pw, 3), (104, 117, 123), dtype=np.uint8)
        canvas[:h0, :w0] = img_bgr
        im_h, im_w = canvas.shape[:2]
        x = torch.from_numpy(preprocess_image(canvas)).unsqueeze(0).to(device)
        scale_box = np.array([im_w, im_h, im_w, im_h], dtype=np.float32)

    key = (im_h, im_w)
    if key not in prior_cache:
        prior_cache[key] = PriorBox(image_size=(im_h, im_w)).forward().to(device)
    priors = prior_cache[key]

    with torch.no_grad():
        loc, conf, _ = model(x)

    boxes = decode(loc.squeeze(0), priors, variances=(0.1, 0.2)).cpu().numpy() * scale_box
    scores = conf.squeeze(0)[:, 1].cpu().numpy()

    inds = np.where(scores > conf_thresh)[0]
    if len(inds) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    boxes, scores = boxes[inds], scores[inds]
    order = scores.argsort()[::-1][:5000]
    boxes, scores = boxes[order], scores[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32)
    keep = py_cpu_nms(dets, nms_thresh)[:750]
    dets = dets[keep]
    # Clip to original image bounds
    dets[:, 0::2] = np.clip(dets[:, 0::2], 0, w0)
    dets[:, 1::2] = np.clip(dets[:, 1::2], 0, h0)
    return dets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--val-images', type=str, default='../datasets/widerface/original/val/images')
    parser.add_argument('--save-folder', type=str, default='widerface_evaluate/widerface_txt')
    parser.add_argument('--img-size', type=int, default=640, help='Max side for single-scale eval (0 = original size)')
    parser.add_argument('--conf-thresh', type=float, default=0.02)
    parser.add_argument('--nms-thresh', type=float, default=0.4)
    parser.add_argument('--save-json', type=str, default='', help='Save Easy/Medium/Hard AP into metrics.json')
    parser.add_argument('--skip-eval', action='store_true', help='Only generate txt files without running AP eval')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = load_model_from_ckpt(args.weights, device, fuse_repvgg=True)

    img_paths = sorted(glob.glob(os.path.join(args.val_images, '*', '*.jpg')))
    assert img_paths, f'No val images found under {args.val_images}/*/*.jpg'

    prior_cache = {}
    for img_path in tqdm(img_paths, desc='WIDER FACE Val'):
        img = cv2.imread(img_path)
        if img is None:
            continue
        dets = infer_image(model, img, args.img_size, device, args.conf_thresh, args.nms_thresh, prior_cache)
        event = os.path.basename(os.path.dirname(img_path))
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(args.save_folder, event, f'{stem}.txt')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(f'{stem}\n{len(dets)}\n')
            for b in dets:
                x, y, w, h, s = b[0], b[1], b[2] - b[0], b[3] - b[1], b[4]
                f.write(f'{int(round(x))} {int(round(y))} {int(round(w))} {int(round(h))} {s:.6f}\n')

    if not args.skip_eval:
        eval_dir = ROOT / 'widerface_evaluate'
        sys.path.insert(0, str(eval_dir))
        from evaluation import evaluation
        aps = evaluation(args.save_folder, str(eval_dir / 'ground_truth'))
        if args.save_json:
            p = Path(args.save_json)
            data = json.loads(p.read_text()) if p.is_file() else {}
            data.update({
                'easy': round(float(aps[0]) * 100.0, 2),
                'medium': round(float(aps[1]) * 100.0, 2),
                'hard': round(float(aps[2]) * 100.0, 2),
            })
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
            print(f'[Eval] Saved AP metrics to {p}')


if __name__ == '__main__':
    main()
