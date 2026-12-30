"""Single-image face & 5-landmark visualization for visual bad-case comparison.

Usage:
    python3 detect.py --weights runs/A1_dsconv/weights/best.pt --image data/test.jpg --out runs/detect/a1.jpg
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from data import preprocess_image
from eval_widerface import load_model_from_ckpt
from layers import PriorBox, decode, decode_landm, py_cpu_nms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--image', type=str, default='data/test.jpg')
    parser.add_argument('--out', type=str, default='runs/detect/result.jpg')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf-thresh', type=float, default=0.5)
    parser.add_argument('--nms-thresh', type=float, default=0.4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = load_model_from_ckpt(args.weights, device, fuse_repvgg=True)

    img = cv2.imread(args.image)
    assert img is not None, f'Cannot read image: {args.image}'
    h0, w0 = img.shape[:2]
    scale = args.img_size / max(h0, w0)
    nh, nw = max(32, int(round(h0 * scale))), max(32, int(round(w0 * scale)))
    ph, pw = (32 - nh % 32) % 32, (32 - nw % 32) % 32
    canvas = np.full((nh + ph, nw + pw, 3), (104, 117, 123), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    im_h, im_w = canvas.shape[:2]

    priors = PriorBox(image_size=(im_h, im_w)).forward().to(device)
    x = torch.from_numpy(preprocess_image(canvas)).unsqueeze(0).to(device)
    with torch.no_grad():
        loc, conf, landms = model(x)

    sx, sy = im_w * (w0 / nw), im_h * (h0 / nh)
    scale_box = np.array([sx, sy] * 2, dtype=np.float32)
    scale_ldm = np.array([sx, sy] * 5, dtype=np.float32)

    boxes = decode(loc.squeeze(0), priors).cpu().numpy() * scale_box
    ldms = decode_landm(landms.squeeze(0), priors).cpu().numpy() * scale_ldm
    scores = conf.squeeze(0)[:, 1].cpu().numpy()

    inds = np.where(scores > args.conf_thresh)[0]
    boxes, ldms, scores = boxes[inds], ldms[inds], scores[inds]
    order = scores.argsort()[::-1][:5000]
    boxes, ldms, scores = boxes[order], ldms[order], scores[order]
    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32)
    keep = py_cpu_nms(dets, args.nms_thresh)
    dets[:, 0::2] = np.clip(dets[:, 0::2], 0, w0)
    dets[:, 1::2] = np.clip(dets[:, 1::2], 0, h0)

    vis = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    for i in keep:
        x1, y1, x2, y2, s = dets[i]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f'{s:.2f}', (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for k in range(5):
            cv2.circle(vis, (int(ldms[i, 2 * k]), int(ldms[i, 2 * k + 1])), 2, colors[k], -1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f'[Detect] {len(keep)} faces -> saved to {out_path}')


if __name__ == '__main__':
    main()
