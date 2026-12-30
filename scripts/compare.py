"""Aggregate runs/*/metrics.json into a comparison table and perform 1-vs-1 ablation diffs.

Usage:
    # 1. Print full summary table (and save runs/summary.md / runs/summary.csv):
    python3 scripts/compare.py

    # 2. Directly compare any two experiments (shows changed/locked variables + metric deltas):
    python3 scripts/compare.py --diff A1_dsconv A6_repvgg

    # 3. Print both 1-vs-1 diff against baseline AND full summary table:
    python3 scripts/compare.py --baseline A1_dsconv --current A6_repvgg
"""

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Core ablation variables checked first, followed by training hyperparameters
CORE_VARS = ('backbone', 'neck', 'act', 'landm_loss', 'fpn_channels', 'pretrained_backbone')
TRAIN_VARS = ('img_size', 'epochs', 'batch_size', 'lr', 'seed')
# Older metrics.json files predate boolean flags; treat missing values as False when comparing.
BOOL_DEFAULTS = {'pretrained_backbone': False}


def _natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', name)]


def _disp_width(text) -> int:
    """Terminal display width (CJK glyphs occupy two columns)."""
    return sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 1 for ch in str(text))


def _pad(text, width: int, align: str = '<') -> str:
    """Width-aware padding so the diff table stays aligned with Chinese headers."""
    text = str(text)
    gap = ' ' * max(0, width - _disp_width(text))
    return text + gap if align == '<' else gap + text


def fmt(v):
    return '-' if v is None or v == '' else str(v)


def fmt_delta(v, base, unit: str = ''):
    if v is None or base is None:
        return '-'
    return f'{v - base:+.2f}{unit}'


def fmt_delta_3(v, base, unit: str = ''):
    if v is None or base is None:
        return '-'
    return f'{v - base:+.3f}{unit}'


def describe_var_diff(base_cfg: dict, cur_cfg: dict):
    """Split variables into (changed_core, changed_train, locked)."""
    changed_core = []
    changed_train = []
    locked = []
    for k in CORE_VARS:
        bv, cv = base_cfg.get(k), cur_cfg.get(k)
        if bv is None and cv is None:
            continue
        if k in BOOL_DEFAULTS:
            bv = BOOL_DEFAULTS[k] if bv is None else bool(bv)
            cv = BOOL_DEFAULTS[k] if cv is None else bool(cv)
        if bv != cv:
            changed_core.append((k, bv, cv))
        else:
            locked.append((k, cv))
    for k in TRAIN_VARS:
        bv, cv = base_cfg.get(k), cur_cfg.get(k)
        if bv is None and cv is None:
            continue
        if bv != cv:
            changed_train.append((k, bv, cv))
        else:
            locked.append((k, cv))
    return changed_core, changed_train, locked


def print_pair_diff(base: dict, cur: dict):
    """Print a clear 1-vs-1 ablation diff between baseline and current experiment."""
    bname, cname = base['name'], cur['name']
    print('\n' + '=' * 72)
    print(f'  消融对比 (1 vs 1):  {bname} (基准)  --->  {cname} (本次)')
    print('=' * 72)

    changed_core, changed_train, locked = describe_var_diff(base, cur)
    if not changed_core and not changed_train:
        print('  [变化变量] 无（配置完全相同）')
    else:
        print('  [本次变化变量]')
        for k, bv, cv in changed_core:
            print(f'    * {_pad(k, 20)}: {fmt(bv)}  --->  {fmt(cv)}')
        for k, bv, cv in changed_train:
            print(f'    * {_pad(k, 20)}: {fmt(bv)}  --->  {fmt(cv)}   (训练超参)')

    if len(changed_core) > 1:
        names = ', '.join(k for k, _, _ in changed_core)
        print(f'  [提醒] 本次同时改动了 {len(changed_core)} 个模型变量 ({names})，不属于严格单变量消融！')
    if changed_train:
        names = ', '.join(k for k, _, _ in changed_train)
        print(f'  [提醒] 训练超参不一致 ({names})，对比结论可能受训练条件影响！')

    if locked:
        locked_str = ', '.join(f'{k}={fmt(v)}' for k, v in locked)
        print(f'  [已锁死变量] {locked_str}')

    print('-' * 72)
    print(f'  {_pad("指标", 14)} | {_pad(bname, 14, ">")} | {_pad(cname, 14, ">")} | {_pad("变化 (Δ)", 14, ">")}')
    print('-' * 72)
    metric_specs = [
        ('Easy AP (%)', 'easy', fmt_delta, '%'),
        ('Medium AP (%)', 'medium', fmt_delta, '%'),
        ('Hard AP (%)', 'hard', fmt_delta, '%'),
        ('Params (M)', 'params_m', fmt_delta_3, 'M'),
        ('FLOPs (G)', 'flops_g', fmt_delta_3, 'G'),
        ('CPU (ms)', 'onnx_cpu_ms', fmt_delta, 'ms'),
    ]
    for label, key, fn, unit in metric_specs:
        bv, cv = base.get(key), cur.get(key)
        delta = fn(cv, bv, unit)
        print(f'  {_pad(label, 14)} | {_pad(fmt(bv), 14, ">")} | {_pad(fmt(cv), 14, ">")} | {_pad(delta, 14, ">")}')
    print('=' * 72 + '\n')


def print_plan_check(cur_cfg: dict, runs_dir: Path, baseline_name: str):
    """Print pre-run ablation variable check card against baseline (if baseline exists)."""
    cname = cur_cfg['name']
    base_file = runs_dir / baseline_name / 'metrics.json'
    print('\n' + '=' * 72)
    print(f'  消融变量检查卡: {cname}  |  对比基准: {baseline_name}')
    print('=' * 72)
    if not base_file.is_file() or baseline_name == cname:
        if baseline_name == cname:
            print('  [模式] 本次运行为基准实验（Baseline），所有参数如下：')
        else:
            print(f'  [模式] 基准实验 {baseline_name} 尚未生成结果，本次全部参数如下：')
        for k in CORE_VARS + TRAIN_VARS:
            if cur_cfg.get(k) is not None:
                print(f'    * {_pad(k, 20)}: {fmt(cur_cfg.get(k))}')
        print('=' * 72 + '\n')
        return

    base = json.loads(base_file.read_text())
    changed_core, changed_train, locked = describe_var_diff(base, cur_cfg)
    if not changed_core and not changed_train:
        print('  [本次变化变量] 无（与基准配置完全一致）')
    else:
        print('  [本次变化变量]')
        for k, bv, cv in changed_core:
            print(f'    * {_pad(k, 20)}: {fmt(bv)}  --->  {fmt(cv)}')
        for k, bv, cv in changed_train:
            print(f'    * {_pad(k, 20)}: {fmt(bv)}  --->  {fmt(cv)}   (训练超参)')

    if len(changed_core) > 1:
        names = ', '.join(k for k, _, _ in changed_core)
        print(f'  [提醒] 本次同时改动了 {len(changed_core)} 个模型变量 ({names})，不属于严格单变量消融！')
    if changed_train:
        names = ', '.join(k for k, _, _ in changed_train)
        print(f'  [提醒] 训练超参与基准不同 ({names})，请注意控制变量！')

    if locked:
        print('  [已锁死变量] ' + ', '.join(f'{k}={fmt(v)}' for k, v in locked))
    print('=' * 72 + '\n')


def load_all_runs(runs_dir: Path) -> list:
    files = sorted(runs_dir.glob('*/metrics.json')) if runs_dir.is_dir() else []
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        d.setdefault('name', f.parent.name)
        rows.append(d)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Compare RetinaFace ablation runs.')
    parser.add_argument('--runs-dir', default=str(ROOT / 'runs'))
    parser.add_argument('--baseline', default='A1_dsconv', help='Baseline experiment name for ΔHard / ΔCPU')
    parser.add_argument('--current', default='', help='If set, also print 1-vs-1 diff against --baseline')
    parser.add_argument('--diff', nargs=2, metavar=('EXP_BASE', 'EXP_NEW'), help='Only compare two specific experiments')
    parser.add_argument('--check', action='store_true', help='Print pre-run variable check card against --baseline')
    parser.add_argument('--name', default='')
    parser.add_argument('--backbone', default=None)
    parser.add_argument('--neck', default=None)
    parser.add_argument('--act', default=None)
    parser.add_argument('--landm-loss', default=None)
    parser.add_argument('--fpn-channels', type=int, default=None)
    parser.add_argument('--pretrained-backbone', action='store_true',
                        help='Whether the backbone is ImageNet-initialised (tracked as an ablation variable)')
    parser.add_argument('--img-size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--out', default=str(ROOT / 'runs' / 'summary.md'))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if args.check:
        fpn_ch = args.fpn_channels if args.fpn_channels is not None else (256 if args.backbone == 'resnet50' else 64)
        cur_cfg = {
            'name': args.name or 'exp',
            'backbone': args.backbone,
            'neck': args.neck,
            'act': args.act,
            'landm_loss': args.landm_loss,
            'fpn_channels': fpn_ch,
            'pretrained_backbone': bool(args.pretrained_backbone),
            'img_size': args.img_size,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'seed': args.seed,
        }
        print_plan_check(cur_cfg, runs_dir, args.baseline)
        return

    rows = load_all_runs(runs_dir)
    if not rows:
        print(f'No metrics.json found under {runs_dir}')
        return

    by_name = {r['name']: r for r in rows}

    # Explicit 1-vs-1 comparison mode
    if args.diff:
        a, b = args.diff
        if a not in by_name:
            raise SystemExit(f'Experiment not found: {a} (available: {sorted(by_name, key=_natural_key)})')
        if b not in by_name:
            raise SystemExit(f'Experiment not found: {b} (available: {sorted(by_name, key=_natural_key)})')
        print_pair_diff(by_name[a], by_name[b])
        return

    # Optional 1-vs-1 diff right before full summary table (called automatically by train.py)
    if args.current and args.current in by_name:
        if args.baseline in by_name and args.baseline != args.current:
            print_pair_diff(by_name[args.baseline], by_name[args.current])
        elif args.baseline == args.current:
            print(f'\n[Compare] {args.current} 本身即为基准实验（后续实验可用 --baseline {args.current} 与它对比）。\n')
        else:
            print(f'\n[Compare] 未找到基准实验 {args.baseline}，暂仅输出汇总表。\n')

    rows.sort(key=lambda r: (0 if r['name'] == args.baseline else 1, _natural_key(r['name'])))
    base = by_name.get(args.baseline, rows[0])

    headers = [
        'Exp', 'Backbone', 'Neck', 'Act', 'LandmLoss',
        'Params(M)', 'FLOPs(G)',
        'Easy', 'Medium', 'Hard', 'ΔHard',
        'CPU(ms)', 'ΔCPU(ms)', 'Note',
    ]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '|' + '|'.join(['---'] * len(headers)) + '|',
    ]
    csv_rows = []
    for r in rows:
        is_base = r['name'] == base['name']
        d_hard = '0.00' if is_base else fmt_delta(r.get('hard'), base.get('hard'))
        d_cpu = '0.00' if is_base else fmt_delta(r.get('onnx_cpu_ms'), base.get('onnx_cpu_ms'))
        vals = [
            r['name'],
            fmt(r.get('backbone')),
            fmt(r.get('neck')),
            fmt(r.get('act')),
            fmt(r.get('landm_loss', 'smooth_l1')),
            fmt(r.get('params_m')),
            fmt(r.get('flops_g')),
            fmt(r.get('easy')),
            fmt(r.get('medium')),
            fmt(r.get('hard')),
            d_hard,
            fmt(r.get('onnx_cpu_ms')),
            d_cpu,
            r.get('note', ''),
        ]
        lines.append('| ' + ' | '.join(vals) + ' |')
        csv_rows.append(dict(zip(headers, vals)))

    table = '\n'.join(lines) + '\n'
    print(f'=== 全部实验汇总表 (基准: {base["name"]}) ===\n')
    print(table)

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(f'# RetinaFace Ablation Summary (Baseline: {base["name"]})\n\n' + table)

    out_csv = out_md.with_suffix('.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(csv_rows)
    print(f'Saved summary to {out_md} and {out_csv}')


if __name__ == '__main__':
    main()
