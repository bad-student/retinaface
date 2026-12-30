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

import inference
from data import Preproc, WiderFaceDetection, detection_collate
from layers import MultiBoxLoss, PriorBox
from models import BACKBONES, NECKS, RetinaFace

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def _resolve_path(p: str) -> Path:
    """Resolve a CLI path against the project root so the entry point works from any cwd."""
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path).resolve()


def _run_py(script: Path, cli_args: list):
    cmd = [sys.executable, str(script), *cli_args]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def run_validation(model, args, device) -> tuple:
    """Predict the full WIDER FACE val split with the in-memory model -> Easy/Medium/Hard AP."""
    txt_dir = Path(args.save_dir) / 'val_txt'
    if txt_dir.is_dir():
        shutil.rmtree(txt_dir)
    model.eval()
    try:
        inference.predict_widerface_dir(
            model, args.val_images, str(txt_dir), device,
            img_size=args.img_size, desc='Val (in-train)',
        )
        return inference.evaluate_widerface_ap(txt_dir)
    finally:
        model.train()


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
    parser.add_argument('--deterministic', action='store_true',
                        help='Force deterministic cuDNN kernels (reduces run-to-run variance, slightly slower)')
    parser.add_argument('--resume', type=str, default='', help='Resume training from a saved checkpoint .pt')

    # Model selection (best.pt)
    parser.add_argument('--val-interval', type=int, default=5,
                        help='Run WIDER FACE val AP every N epochs and pick best.pt by mean AP '
                             '(0 = fall back to train loss, i.e. no validation)')

    # Pipeline toggles
    parser.add_argument('--check-only', action='store_true', help='Only print ablation variable check card and exit')
    parser.add_argument('--skip-eval', action='store_true',
                        help='Skip the post-training WIDER FACE eval (in-train --val-interval is unaffected)')
    parser.add_argument('--skip-export', action='store_true', help='Skip ONNX export & CPU benchmark after training')
    args = parser.parse_args()

    # PriorBox computes feature-map sizes with ceil(H/stride) while the backbones downsample with
    # floor() for some stems (e.g. ConvNeXt 4x4/s4), so non-multiples of 32 silently desync
    # anchors from predictions and blow up deep inside the loss.
    if args.img_size <= 0 or args.img_size % 32 != 0:
        parser.error(f'--img-size must be a positive multiple of 32 (got {args.img_size})')

    # Resolve data / output paths against the project root, not the current working directory.
    args.train_label = str(_resolve_path(args.train_label))
    args.val_images = str(_resolve_path(args.val_images))
    if args.resume:
        args.resume = str(_resolve_path(args.resume))
    started_at = time.strftime('%Y-%m-%d %H:%M:%S')

    note = args.note or f'{args.backbone} | {args.neck} | {args.act} | {args.landm_loss}'
    save_root = _resolve_path(args.save_root)
    save_dir = save_root / args.name
    weights_dir = save_dir / 'weights'
    metrics_path = save_dir / 'metrics.json'
    args.save_dir = str(save_dir)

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
    if args.pretrained_backbone:
        check_args.append('--pretrained-backbone')
    _run_py(ROOT / 'scripts' / 'compare.py', check_args)
    if args.check_only:
        return

    set_seed(args.seed, deterministic=args.deterministic)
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
    print(f'[Loader] {len(loader)} batches/epoch')

    # Model selection strategy: WIDER FACE val AP (comparable across backbones) instead of train
    # loss (whose scale depends on the backbone's output distribution).
    val_enabled = args.val_interval > 0
    if val_enabled and not Path(args.val_images).is_dir():
        print(f'[Val] WARNING: --val-images not found at {args.val_images}; falling back to train-loss selection')
        val_enabled = False
    print(f'[Selection] best.pt = {"val AP (mean of Easy/Medium/Hard)" if val_enabled else "lowest train loss"}'
          + (f' | validated every {args.val_interval} epochs' if val_enabled else ''))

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
    best_score = -1.0  # best mean val AP (%) seen so far
    global_step = 0
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(resume_ckpt['model'])
        if 'optimizer' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer'])
        if 'scheduler' in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt['scheduler'])
        if 'scaler' in resume_ckpt:
            scaler.load_state_dict(resume_ckpt['scaler'])
        start_epoch = int(resume_ckpt.get('epoch', 0)) + 1
        best_loss = float(resume_ckpt.get('best_loss', resume_ckpt.get('loss', float('inf'))))
        best_score = float(resume_ckpt.get('best_score', -1.0))
        global_step = int(resume_ckpt.get('global_step', 0))
        print(f'[Resume] Loaded {args.resume} -> continuing from epoch {start_epoch}/{args.epochs} '
              f'(best_loss={best_loss:.4f}, best_val_AP={best_score:.2f})')

    if start_epoch > args.epochs:
        print(f'[Resume] Checkpoint already reached epoch {start_epoch - 1} >= --epochs {args.epochs}; '
              f'nothing to train. Raise --epochs or remove {save_dir} to start over.')
        writer.close()
        return

    t0 = time.time()
    print(f'\n==================== [1/4] Training {args.name} ====================')

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        # Accumulate on-device tensors and sync to the host once per epoch (plus a light
        # progress refresh) instead of calling .item() four times per step.
        acc = torch.zeros(4, device=device)
        n_steps = 0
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
            n_steps += 1
            acc[0] += loss_l.detach()
            acc[1] += loss_c.detach()
            acc[2] += loss_landm.detach()
            acc[3] += loss.detach()

            if n_steps % 50 == 0 or n_steps == len(loader):
                cur_loc, cur_cls, cur_ldm, _ = (acc / n_steps).tolist()
                pbar.set_postfix(loc=f'{cur_loc:.3f}', cls=f'{cur_cls:.3f}', ldm=f'{cur_ldm:.3f}',
                                 lr=f'{optimizer.param_groups[0]["lr"]:.5f}')

        nb = max(1, n_steps)
        m_loc, m_cls, m_ldm, m_tot = (acc / nb).tolist()
        writer.add_scalar('train/loss_loc', m_loc, epoch)
        writer.add_scalar('train/loss_cls', m_cls, epoch)
        writer.add_scalar('train/loss_landm', m_ldm, epoch)
        writer.add_scalar('train/loss_total', m_tot, epoch)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], epoch)

        # Model selection: mean WIDER FACE val AP when validation is on, else the old train loss.
        val_aps = None
        if val_enabled:
            is_best = False
            if epoch % args.val_interval == 0 or epoch == args.epochs:
                val_aps = run_validation(model, args, device)
                val_score = sum(val_aps) / len(val_aps)
                for subset, ap in zip(('easy', 'medium', 'hard'), val_aps):
                    writer.add_scalar(f'val/AP_{subset}', ap, epoch)
                writer.add_scalar('val/AP_mean', val_score, epoch)
                is_best = val_score > best_score
                best_score = max(best_score, val_score)
                print(f'[Val] epoch {epoch}: Easy={val_aps[0]:.2f} Medium={val_aps[1]:.2f} '
                      f'Hard={val_aps[2]:.2f} mean={val_score:.2f} | best={best_score:.2f}'
                      f'{" -> best.pt" if is_best else ""}')
        else:
            is_best = m_tot < best_loss
        best_loss = min(best_loss, m_tot)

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
            'best_score': best_score,
            'val_aps': None if val_aps is None else [round(v, 2) for v in val_aps],
            'selection': 'val_ap' if val_enabled else 'train_loss',
            'pretrained_backbone': bool(args.pretrained_backbone),
            'deterministic': bool(args.deterministic),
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
    metric = f'best val AP mean={best_score:.2f}' if val_enabled else f'best_loss={best_loss:.4f}'
    print(f'[Done] {args.epochs} epochs in {(time.time() - t0) / 3600:.2f}h | {metric} | saved to {weights_dir}')

    # Always write a fresh metrics.json (never inherit stale AP / params from an earlier run
    # of the same --name when --skip-eval or --skip-export is set).
    meta = {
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
        'selection': 'val_ap' if val_enabled else 'train_loss',
        'val_interval': args.val_interval,
        'val_score': round(best_score, 2) if val_enabled else None,
        'pretrained_backbone': bool(args.pretrained_backbone),
        'deterministic': bool(args.deterministic),
        'started_at': started_at,
    }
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
