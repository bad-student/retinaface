"""Export RetinaFace to static ONNX (with RepVGG fusion check, onnxsim, FLOPs & CPU latency benchmark).

Usage:
    # Profile any backbone/neck BEFORE training (no weights required):
    python3 export_onnx.py --backbone repvgg --neck fpn_ssh --act relu --img-size 640

    # Export a trained checkpoint and record metrics into metrics.json:
    python3 export_onnx.py --weights runs/A6_repvgg/weights/best.pt --simplify --name A6_repvgg --note "RepVGG" --save-json runs/A6_repvgg/metrics.json
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import BACKBONES, NECKS, RetinaFace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='', help='Trained checkpoint .pt (omit to profile untrained arch)')
    parser.add_argument('--backbone', type=str, default='mobilenet025', choices=BACKBONES)
    parser.add_argument('--neck', type=str, default='fpn_ssh', choices=NECKS)
    parser.add_argument('--act', type=str, default='relu')
    parser.add_argument('--landm-loss', type=str, default='smooth_l1')
    parser.add_argument('--baseline', type=str, default='')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--opset', type=int, default=12)
    parser.add_argument('--simplify', action='store_true')
    parser.add_argument('--runs', type=int, default=50)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--note', type=str, default='')
    parser.add_argument('--save-json', type=str, default='')
    args = parser.parse_args()

    ckpt = None
    if args.weights:
        ckpt = torch.load(args.weights, map_location='cpu', weights_only=True)
        backbone = ckpt['backbone']
        neck = ckpt['neck']
        act = ckpt['act']
        landm_loss = ckpt.get('landm_loss', args.landm_loss)
        fpn_ch = ckpt.get('fpn_channels')
        model = RetinaFace(backbone=backbone, neck=neck, act=act, fpn_channels=fpn_ch).eval()
        model.load_state_dict(ckpt['model'])
        onnx_path = str(Path(args.weights).with_suffix('.onnx'))
    else:
        backbone, neck, act, landm_loss = args.backbone, args.neck, args.act, args.landm_loss
        model = RetinaFace(backbone=backbone, neck=neck, act=act).eval()
        onnx_path = f'weights/{backbone}_{neck}_{act}.onnx'
        Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)

    x = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.no_grad():
        y_before = model(x)

    # Fuse RepVGG blocks (if any) and verify exact numerical equivalence
    n_fused = model.reparameterize()
    if n_fused > 0:
        with torch.no_grad():
            y_after = model(x)
        max_fuse_diff = max((a - b).abs().max().item() for a, b in zip(y_before, y_after))
        print(f'[RepVGG] Fused {n_fused} blocks | max |before - after| = {max_fuse_diff:.2e}')
        assert max_fuse_diff < 1e-3, f'RepVGG fusion mismatch too large: {max_fuse_diff}'
        y_ref = y_after
    else:
        y_ref = y_before

    # Profile Params & FLOPs on a deepcopy so thop buffers never pollute the exported model
    from thop import profile
    macs, params = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
    params_m = round(params / 1e6, 3)
    flops_g = round(macs * 2 / 1e9, 3)
    print(f'[Profile] {backbone} + {neck} ({act}) @ {args.img_size} | Params={params_m:.3f}M | FLOPs={flops_g:.3f}G')

    # Export ONNX
    import onnx
    torch.onnx.export(
        model,
        x,
        onnx_path,
        opset_version=args.opset,
        input_names=['input'],
        output_names=['bbox', 'cls', 'landm'],
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    if args.simplify:
        import onnxsim
        onnx_model, ok = onnxsim.simplify(onnx_model)
        assert ok, 'onnxsim failed'
        onnx.save(onnx_model, onnx_path)
    print(f'[ONNX] Exported to {onnx_path}')

    # Verify numerical consistency & measure ONNX Runtime CPU latency
    import onnxruntime as ort
    opts = ort.SessionOptions()
    if args.threads > 0:
        opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name
    x_np = x.numpy()
    y_ort = sess.run(None, {inp_name: x_np})
    max_ort_diff = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(y_ref, y_ort))

    for _ in range(10):
        sess.run(None, {inp_name: x_np})
    t0 = time.perf_counter()
    for _ in range(args.runs):
        sess.run(None, {inp_name: x_np})
    cpu_ms = round((time.perf_counter() - t0) * 1000.0 / args.runs, 2)
    print(f'[ORT-CPU] max diff={max_ort_diff:.2e} | latency={cpu_ms:.2f} ms (threads={args.threads})')

    if args.save_json:
        p = Path(args.save_json)
        data = json.loads(p.read_text()) if p.is_file() else {}
        data.update({
            'name': args.name or p.parent.name,
            'note': args.note or f'{backbone} + {neck} ({act})',
            'backbone': backbone,
            'neck': neck,
            'act': act,
            'landm_loss': landm_loss,
            'fpn_channels': model.fpn_channels,
            'img_size': ckpt.get('img_size', args.img_size) if ckpt else args.img_size,
            'epochs': ckpt.get('epochs', ckpt.get('epoch')) if ckpt else None,
            'batch_size': ckpt.get('batch_size') if ckpt else None,
            'lr': ckpt.get('lr') if ckpt else None,
            'seed': ckpt.get('seed') if ckpt else None,
            'baseline': args.baseline or data.get('baseline', ''),
            'params_m': params_m,
            'flops_g': flops_g,
            'onnx_cpu_ms': cpu_ms,
            'onnx_path': onnx_path,
            'opset': args.opset,
            'ort_threads': args.threads,
        })
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
        print(f'[Save] Updated {p}')


if __name__ == '__main__':
    main()
