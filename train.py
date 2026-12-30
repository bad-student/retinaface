"""Pure-PyTorch RetinaFace training & single-variable ablation entry point.

One command runs the full transparent ablation pipeline:
  [0/4] Pre-run variable check card (highlights changed vs locked variables vs --baseline)
  [1/4] Training (AMP + Cosine LR + TensorBoard + --resume)
  [2/4] WIDER FACE Val AP evaluation (skip with --skip-eval)
  [3/4] RepVGG fusion + ONNX export + CPU latency benchmark (skip with --skip-export)
  [4/4] Automatic 1-vs-1 diff against --baseline + runs/summary.md update

Usage:
    # 1. Run baseline
    python3 train.py --name A1_dsconv --backbone mobilenet025 --neck fpn_ssh --act relu --landm-loss smooth_l1 --epochs 100 --baseline A1_dsconv --note "基准线: DSConv"

    # 2. Change ONLY one variable (e.g. backbone -> repvgg) and auto-compare against A1_dsconv
    python3 train.py --name A6_repvgg --backbone repvgg --neck fpn_ssh --act relu --landm-loss smooth_l1 --epochs 100 --baseline A1_dsconv --note "只换Backbone: RepVGG"
"""

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import Preproc, WiderFaceDetection, detection_collate
from layers import MultiBoxLoss, PriorBox
from models import BACKBONES, NECKS, RetinaFace

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _run_py(script: Path, cli_args: list):
    cmd = [sys.executable, str(script), *cli_args]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    parser = argparse.ArgumentParser(description='Train RetinaFace and run automatic eval/export/ablation diff.')

    # Experiment identity & comparison
    parser.add_argument('--name', type=str, default='exp', help='Experiment name (e.g. A1_dsconv, A6_repvgg)')
    parser.add_argument('--baseline', type=str, default='A1_dsconv', help='Baseline experiment name to compare against')
    parser.add_argument('--note', type=str, default='', help='Short note describing what variable this run changes')
    parser.add_argument('--save-root', type=str, default='runs')

    # Core ablation variables
    parser.add_argument('--backbone', type=str, default='mobilenet025', choices=BACKBONES)
    parser.add_argument('--neck', type=str, default='fpn_ssh', choices=NECKS)
    parser.add_argument('--act', type=str, default='relu', choices=('relu', 'relu6', 'leaky_relu', 'silu', 'gelu'))
    parser.add_argument('--landm-loss', type=str, default='smooth_l1', choices=('smooth_l1', 'wing'))
    parser.add_argument('--fpn-channels', type=int, default=None, help='Default: 64 (lightweight) / 256 (resnet50)')
    parser.add_argument('--pretrained-backbone', action='store_true', help='Use ImageNet weights (resnet50)')

    # Dataset & training hyperparameters (keep locked across ablations)
    parser.add_argument('--train-label', type=str, default='../datasets/widerface/original/train/label.txt')
    parser.add_argument('--val-images', type=str, default='../datasets/widerface/original/val/images')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--warmup-epochs', type=int, default=3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-amp', action='store_true', help='Disable CUDA mixed precision')
    parser.add_argument('--resume', type=str, default='', help='Resume training from a saved checkpoint .pt')

    # Pipeline toggles
    parser.add_argument('--check-only', action='store_true', help='Only print ablation variable check card and exit')
    parser.add_argument('--skip-eval', action='store_true', help='Skip WIDER FACE validation after training')
    parser.add_argument('--skip-export', action='store_true', help='Skip ONNX export & CPU benchmark after training')
    args = parser.parse_args()

    note = args.note or f'{args.backbone} | {args.neck} | {args.act} | {args.landm_loss}'
    save_root = Path(args.save_root)
    if not save_root.is_absolute():
        save_root = ROOT / save_root
    save_dir = save_root / args.name
    weights_dir = save_dir / 'weights'
    metrics_path = save_dir / 'metrics.json'

    # 0. Pre-run ablation variable check card (transparently shows changed vs locked vars)
    check_args = [
        '--runs-dir', str(save_root),
        '--check',
        '--baseline', args.baseline,
        '--name', args.name,
        '--backbone', args.backbone,
        '--neck', args.neck,
        '--act', args.act,
        '--landm-loss', args.landm_loss,
        '--img-size', str(args.img_size),
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
        '--lr', str(args.lr),
        '--seed', str(args.seed),
    ]
    if args.fpn_channels is not None:
        check_args += ['--fpn-channels', str(args.fpn_channels)]
    _run_py(ROOT / 'scripts' / 'compare.py', check_args)
    if args.check_only:
        return

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and (not args.no_amp)

    weights_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(save_dir / 'tb'))

    # 1. Model
    model = RetinaFace(
        backbone=args.backbone,
        neck=args.neck,
        act=args.act,
        fpn_channels=args.fpn_channels,
        pretrained_backbone=args.pretrained_backbone,
    ).to(device)
    fpn_channels = model.fpn_channels
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'[Model] backbone={args.backbone} | neck={args.neck} | act={args.act} | landm_loss={args.landm_loss} | params={n_params:.3f}M | device={device} | amp={use_amp}')

    # 2. Priors & Loss
    priors = PriorBox(image_size=(args.img_size, args.img_size)).forward().to(device)
    criterion = MultiBoxLoss(num_classes=2, overlap_thresh=0.35, neg_pos=7, landm_loss_type=args.landm_loss)

    # 3. Data
    dataset = WiderFaceDetection(args.train_label, preproc=Preproc(img_dim=args.img_size))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=detection_collate,
        pin_memory=(device.type == 'cuda'),
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )
    print(f'[Data] {len(dataset)} images | {len(loader)} batches/epoch')

    # 4. Optimizer & Cosine LR with linear warmup
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    total_steps = args.epochs * len(loader)
    warmup_steps = min(args.warmup_epochs * len(loader), max(total_steps // 10, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 5. Resume & Train loop
    start_epoch = 1
    best_loss = float('inf')
    global_step = 0
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt['model'])
        if 'optimizer' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer'])
        if 'scheduler' in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt['scheduler'])
        if 'scaler' in resume_ckpt:
            scaler.load_state_dict(resume_ckpt['scaler'])
        start_epoch = int(resume_ckpt.get('epoch', 0)) + 1
        best_loss = float(resume_ckpt.get('best_loss', resume_ckpt.get('loss', float('inf'))))
        global_step = int(resume_ckpt.get('global_step', 0))
        print(f'[Resume] Loaded {args.resume} -> continuing from epoch {start_epoch}/{args.epochs} (best_loss={best_loss:.4f})')

    t0 = time.time()
    print(f'\n==================== [1/4] Training {args.name} ====================')

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        m_loc = m_cls = m_ldm = m_tot = 0.0
        pbar = tqdm(loader, desc=f'Epoch {epoch:03d}/{args.epochs:03d}', ncols=110)

        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                preds = model(imgs)
                loss_l, loss_c, loss_landm = criterion(preds, priors, targets)
                loss = 2.0 * loss_l + loss_c + loss_landm

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Only step LR scheduler when GradScaler did not skip optimizer.step() due to overflow
            if (not use_amp) or (scaler.get_scale() >= scale_before):
                scheduler.step()

            global_step += 1
            m_loc += loss_l.item()
            m_cls += loss_c.item()
            m_ldm += loss_landm.item()
            m_tot += loss.item()

            lr_now = optimizer.param_groups[0]['lr']
            pbar.set_postfix(
                loc=f'{loss_l.item():.3f}',
                cls=f'{loss_c.item():.3f}',
                ldm=f'{loss_landm.item():.3f}',
                lr=f'{lr_now:.5f}',
            )

        nb = max(1, len(loader))
        m_loc, m_cls, m_ldm, m_tot = m_loc / nb, m_cls / nb, m_ldm / nb, m_tot / nb
        writer.add_scalar('train/loss_loc', m_loc, epoch)
        writer.add_scalar('train/loss_cls', m_cls, epoch)
        writer.add_scalar('train/loss_landm', m_ldm, epoch)
        writer.add_scalar('train/loss_total', m_tot, epoch)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], epoch)

        is_best = m_tot < best_loss
        if is_best:
            best_loss = m_tot

        ckpt = {
            'epoch': epoch,
            'epochs': args.epochs,
            'backbone': args.backbone,
            'neck': args.neck,
            'act': args.act,
            'landm_loss': args.landm_loss,
            'fpn_channels': fpn_channels,
            'img_size': args.img_size,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'seed': args.seed,
            'loss': m_tot,
            'best_loss': best_loss,
            'global_step': global_step,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
        }
        torch.save(ckpt, weights_dir / 'last.pt')
        if is_best:
            torch.save(ckpt, weights_dir / 'best.pt')

    writer.close()
    best_pt = weights_dir / 'best.pt'
    print(f'[Done] {args.epochs} epochs in {(time.time() - t0) / 3600:.2f}h | best_loss={best_loss:.4f} | saved to {weights_dir}')

    # Always record full experiment config into metrics.json even if eval/export are skipped
    meta = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    meta.update({
        'name': args.name,
        'note': note,
        'backbone': args.backbone,
        'neck': args.neck,
        'act': args.act,
        'landm_loss': args.landm_loss,
        'fpn_channels': fpn_channels,
        'img_size': args.img_size,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'seed': args.seed,
        'baseline': args.baseline,
        'best_loss': round(best_loss, 4),
    })
    metrics_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')

    # Free training memory before running eval / ONNX export subprocesses
    del model, optimizer, scaler, loader, dataset
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if not args.skip_eval:
        print(f'\n==================== [2/4] WIDER FACE Eval {args.name} ====================')
        txt_dir = ROOT / 'widerface_evaluate' / f'widerface_txt_{args.name}'
        if txt_dir.exists():
            shutil.rmtree(txt_dir)
        _run_py(ROOT / 'eval_widerface.py', [
            '--weights', str(best_pt),
            '--val-images', args.val_images,
            '--save-folder', str(txt_dir),
            '--img-size', str(args.img_size),
            '--save-json', str(metrics_path),
        ])

    if not args.skip_export:
        print(f'\n==================== [3/4] Export ONNX & Benchmark {args.name} ====================')
        _run_py(ROOT / 'export_onnx.py', [
            '--weights', str(best_pt),
            '--img-size', str(args.img_size),
            '--landm-loss', args.landm_loss,
            '--baseline', args.baseline,
            '--simplify',
            '--name', args.name,
            '--note', note,
            '--save-json', str(metrics_path),
        ])

    print(f'\n==================== [4/4] Ablation Diff & Summary Table ====================')
    _run_py(ROOT / 'scripts' / 'compare.py', [
        '--runs-dir', str(save_root),
        '--baseline', args.baseline,
        '--current', args.name,
        '--out', str(save_root / 'summary.md'),
    ])


if __name__ == '__main__':
    main()
