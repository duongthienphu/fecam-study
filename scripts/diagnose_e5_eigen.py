"""E5-eigen step 1: diagnose the base vs incremental distance-scale gap.

Per backbone checkpoint, measure each class's own-class squared Mahalanobis
distance on train (in-sample), test, and split-half held-out train, overall and
per eigenvalue-rank bin (see src/engine/e5_eigen_diag.py). Variants: the E1
setting and `volume`. Feature extraction is shared with run_e5.py.

Outputs in --output-dir: diagnosis.json, diag_classes.csv, diag_summary.csv,
diag_bins.csv, diag_figure.png.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from run_e5 import extract_all
from run_experiment import ROOT, load_config, validate_checkpoint, write_json
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5_eigen_diag import SOURCES, diagnose_variant, summarize
from src.engine.train_base import load_checkpoint

VARIANTS = (('diag_a1_E1', 'diag', 1.0), ('volume', 'volume', None))
INK, GRID, BLUE, ORANGE = '#191919', '#e7e7e7', '#257de0', '#f47230'
COLORS = {'base': BLUE, 'incremental': ORANGE}
BIN_LABELS = ('top 1/32', '1/32-1/8', '1/8-1/2', 'bottom 1/2')


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_tables(report):
    classes, summary, bins = [], [], []
    for entry in report['diagnosis']:
        key = {'backbone_seed': entry['backbone_seed'], 'variant': entry['variant']}
        for r in entry['classes']:
            classes.append({**key, 'class_id': r['class_id'], 'group': r['group'],
                            **{f'd2_{s}': round(r[f'd2_{s}'], 5) for s in SOURCES}})
        for group, s in entry['summary'].items():
            summary.append({**key, 'group': group, 'n_classes': s['n_classes'],
                            **{k: round(v, 5) for k, v in s.items()
                               if k.startswith(('d2_', 'ratio_'))}})
            for source in SOURCES:
                for i, label in enumerate(BIN_LABELS):
                    bins.append({**key, 'group': group, 'source': source, 'eigen_bin': label,
                                 'mean_d2': round(s['bins'][source][i], 5)})
    return classes, summary, bins


def plot(report, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [e for e in report['diagnosis'] if e['variant'] == 'diag_a1_E1']
    seeds = [e['backbone_seed'] for e in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for k, source in enumerate(SOURCES):
        for j, group in enumerate(('base', 'incremental')):
            values = [e['summary'][group][f'd2_{source}'] for e in rows]
            x = k + (j - 0.5) * 0.22
            ax.bar(x, np.mean(values), 0.2, color=COLORS[group],
                   label=group if k == 0 else None, zorder=2)
            ax.scatter([x] * len(values), values, s=8, color=INK, zorder=3)
    ax.set_xticks(range(len(SOURCES)), SOURCES, rotation=20)
    ax.set_title('Median d² tới đúng lớp (E1)', loc='left', fontsize=10)
    ax.legend(frameon=False)
    ax = axes[1]
    for j, group in enumerate(('base', 'incremental')):
        values = [e['summary'][group]['ratio_test_half_over_heldout'] for e in rows]
        ax.bar(j, np.mean(values), 0.6, color=COLORS[group], zorder=2)
        ax.scatter([j] * len(values), values, s=10, color=INK, zorder=3)
    ax.set_xticks([0, 1], ['base', 'incremental'])
    ax.set_title('test / train held-out (cùng cỡ fit)', loc='left', fontsize=10)
    ax = axes[2]
    for j, group in enumerate(('base', 'incremental')):
        values = np.mean([e['summary'][group]['bin_ratio_test_half_over_heldout']
                          for e in rows], axis=0)
        ax.bar(np.arange(len(values)) + (j - 0.5) * 0.35, values, 0.33,
               color=COLORS[group], label=group, zorder=2)
    ax.set_xticks(range(len(BIN_LABELS)), BIN_LABELS, rotation=20)
    ax.set_title('test / held-out theo nhóm trị riêng', loc='left', fontsize=10)
    for ax in axes[1:]:
        ax.axhline(1, color=INK, linewidth=0.8)
    for ax in axes:
        ax.grid(axis='y', color=GRID, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.suptitle(f'E5-eigen bước 1: nguồn gốc chênh lệch thang d² (seed {", ".join(map(str, seeds))})',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5_eigen_diag')
    parser.add_argument('--features-dir')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    config0 = load_config(ROOT / args.config)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    features_dir = Path(args.features_dir) if args.features_dir else output / 'features'
    split = TaskSplit(**config0['split'])
    data_root = Path(config0['dataset']['root'])
    data = load_cifar100(data_root if data_root.is_absolute() else ROOT / data_root)
    report = {'experiment': 'e5-eigen-diagnosis', 'tasks': split.tasks, 'diagnosis': []}
    for checkpoint in args.checkpoints:
        checkpoint = Path(checkpoint).resolve()
        _, metadata = load_checkpoint(checkpoint, 'cpu')
        seed = metadata['config']['seed']
        config = dict(config0, seed=seed)
        validate_checkpoint(metadata, config, split)
        feats = extract_all(data, split, config, checkpoint, args.device,
                            features_dir / f'seed{seed}.pt')
        x, y, _ = feats['train']
        tx, ty, _ = feats['test']
        for name, method, param in VARIANTS:
            records = diagnose_variant(config0['classifier'], split.tasks, x, y, tx, ty,
                                       method, param)
            summary = summarize(records)
            report['diagnosis'].append({'backbone_seed': seed, 'variant': name,
                                        'checkpoint_sha256': feats['checkpoint_sha256'],
                                        'classes': records, 'summary': summary})
            for group, s in summary.items():
                print(f'seed{seed} {name:11s} {group:11s} d2 train_in={s["d2_train_in"]:.3f} '
                      f'test={s["d2_test_full"]:.3f} heldout={s["d2_heldout"]:.3f} '
                      f'test_half={s["d2_test_half"]:.3f} | '
                      f'test/train={s["ratio_test_over_train_in"]:.2f} '
                      f'test_half/heldout={s["ratio_test_half_over_heldout"]:.2f}', flush=True)
    report['status'] = 'completed'
    write_json(output / 'diagnosis.json', report)
    classes, summary, bins = csv_tables(report)
    write_csv(output / 'diag_classes.csv', classes)
    write_csv(output / 'diag_summary.csv', summary)
    write_csv(output / 'diag_bins.csv', bins)
    plot(report, output / 'diag_figure.png')
    print(f'Wrote {output}')


if __name__ == '__main__':
    sys.exit(main())
