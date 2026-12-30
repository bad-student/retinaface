"""Aggregate runs/*/metrics.json into a clean Markdown + CSV comparison table.

Usage:
    python3 scripts/compare.py
    python3 scripts/compare.py --baseline A1_dsconv --out runs/summary.md
"""

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', name)]


def fmt(v):
    return '-' if v is None else str(v)


def fmt_delta(v, base):
    if v is None or base is None:
        return '-'
    return f'{v - base:+.2f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-dir', default=str(ROOT / 'runs'))
    parser.add_argument('--baseline', default='A1_dsconv')
    parser.add_argument('--out', default=str(ROOT / 'runs' / 'summary.md'))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    files = sorted(runs_dir.glob('*/metrics.json')) if runs_dir.is_dir() else []
    if not files:
        print(f'No metrics.json found under {runs_dir}')
        return

    rows = []
    for f in files:
        d = json.loads(f.read_text())
        d.setdefault('name', f.parent.name)
        rows.append(d)

    rows.sort(key=lambda r: (0 if r['name'] == args.baseline else 1, _natural_key(r['name'])))
    base = next((r for r in rows if r['name'] == args.baseline), rows[0])

    headers = [
        'Exp', 'Note', 'Params(M)', 'FLOPs(G)',
        'Easy', 'Medium', 'Hard', 'ΔHard',
        'CPU(ms)', 'ΔCPU(ms)',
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
            r.get('note', ''),
            fmt(r.get('params_m')),
            fmt(r.get('flops_g')),
            fmt(r.get('easy')),
            fmt(r.get('medium')),
            fmt(r.get('hard')),
            d_hard,
            fmt(r.get('onnx_cpu_ms')),
            d_cpu,
        ]
        lines.append('| ' + ' | '.join(vals) + ' |')
        csv_rows.append(dict(zip(headers, vals)))

    table = '\n'.join(lines) + '\n'
    print(table)

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('# Platform A (Pure-PyTorch RetinaFace) Ablation Summary\n\n' + table)

    out_csv = out_md.with_suffix('.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(csv_rows)
    print(f'Saved summary to {out_md} and {out_csv}')


if __name__ == '__main__':
    main()
