"""Single-image face & 5-landmark visualization for visual bad-case comparison.

Usage:
    python3 detect.py --weights runs/A1_dsconv/weights/best.pt --image data/test.jpg --out runs/detect/a1.jpg
"""

import argparse
from pathlib import Path

import cv2
import torch

from inference import detect, load_model_from_ckpt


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

    dets, ldms = detect(
        model, img, device,
        img_size=args.img_size, conf_thresh=args.conf_thresh, nms_thresh=args.nms_thresh,
        want_landmarks=True,
    )

    vis = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    for (x1, y1, x2, y2, s), lm in zip(dets, ldms):
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f'{s:.2f}', (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for k in range(5):
            cv2.circle(vis, (int(lm[2 * k]), int(lm[2 * k + 1])), 2, colors[k], -1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f'[Detect] {len(dets)} faces -> saved to {out_path}')


if __name__ == '__main__':
    main()
