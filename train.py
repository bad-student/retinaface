"""Clean PyTorch 2.4.1 training script for RetinaFace conv-block ablations.

Usage:
    python3 train.py --backbone mobilenet025 --neck fpn_ssh --act relu --epochs 100 --batch-size 32 --name A1_dsconv
"""

import argparse
import math
import os
import random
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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', type=str, default='mobilenet025', choices=BACKBONES)
    parser.add_argument('--neck', type=str, default='fpn_ssh', choices=NECKS)
    parser.add_argument('--act', type=str, default='relu', choices=('relu', 'relu6', 'leaky_relu', 'silu', 'gelu'))
    parser.add_argument('--landm-loss', type=str, default='smooth_l1', choices=('smooth_l1', 'wing'))
    parser.add_argument('--fpn-channels', type=int, default=None, help='Default: 64 (lightweight) / 256 (resnet50)')
    parser.add_argument('--pretrained-backbone', action='store_true', help='Use ImageNet weights (resnet50)')

    parser.add_argument('--train-label', type=str, default='../datasets/widerface/original/train/label.txt')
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
    parser.add_argument('--name', type=str, default='exp')
    parser.add_argument('--save-root', type=str, default='runs')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and (not args.no_amp)

    save_dir = Path(args.save_root) / args.name
    weights_dir = save_dir / 'weights'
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
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'[Model] backbone={args.backbone} | neck={args.neck} | act={args.act} | params={n_params:.3f}M | device={device} | amp={use_amp}')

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
            'backbone': args.backbone,
            'neck': args.neck,
            'act': args.act,
            'landm_loss': args.landm_loss,
            'fpn_channels': model.fpn_channels,
            'img_size': args.img_size,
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
    print(f'[Done] {args.epochs} epochs in {(time.time() - t0) / 3600:.2f}h | best_loss={best_loss:.4f} | saved to {weights_dir}')


if __name__ == '__main__':
    main()
