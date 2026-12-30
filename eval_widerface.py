"""Run WIDER FACE validation inference and compute official Easy / Medium / Hard AP.

Usage:
    python3 eval_widerface.py --weights runs/A1_dsconv/weights/best.pt --img-size 640 --save-json runs/A1_dsconv/metrics.json
"""

import argparse
import json
from pathlib import Path

import torch

from inference import evaluate_widerface_ap, load_model_from_ckpt, predict_widerface_dir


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

    n_imgs = predict_widerface_dir(
        model, args.val_images, args.save_folder, device,
        img_size=args.img_size, conf_thresh=args.conf_thresh, nms_thresh=args.nms_thresh,
        desc=f'WIDER FACE Val ({args.img_size}px)',
    )
    print(f'[Eval] Wrote predictions for {n_imgs} images to {args.save_folder}')

    if args.skip_eval:
        return

    aps = evaluate_widerface_ap(args.save_folder)
    if args.save_json:
        p = Path(args.save_json)
        data = json.loads(p.read_text()) if p.is_file() else {}
        data.update({
            'easy': round(aps[0], 2),
            'medium': round(aps[1], 2),
            'hard': round(aps[2], 2),
        })
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
        print(f'[Eval] Saved AP metrics to {p}')


if __name__ == '__main__':
    main()
