"""Tables and figure for E5-eigen from outputs/e5_eigen/results.json.

Outputs (in --output-dir, default <results dir>/report):
  e5_eigen_table_seed{S}.csv  one row per variant: accuracy on all seen classes at
                              T0..T5, Avg, Final, Acc_base, Acc_incremental and the
                              change vs the E1 setting (diag_a1_E1).
  e5_eigen_table_mean.csv     the same averaged over seeds, with sample SD of Final.
  e5_eigen_diagnostics.csv    last-task scale/group diagnostics per variant and seed.
  e5_eigen_figure.png         Final, Acc_base and Acc_incremental per variant
                              (bars = seed mean, dots = seeds).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.e5_eigen import REFERENCE

INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#b4b4b4'
DIAG_KEYS = ('own_d2_base_median', 'own_d2_inc_median', 'base_group_known_acc',
             'inc_group_known_acc', 'base_to_inc', 'inc_to_base')


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(result):
    seen = [s['seen_accuracy'] for s in result['sessions']]
    return {**{f'T{i}': v for i, v in enumerate(seen)}, 'Avg': result['avg_acc'],
            'Final': result['final_acc'], 'Acc_base': result['final_base_acc'],
            'Acc_incremental': result['final_incremental_acc']}


def index(results):
    found = {(t['backbone_seed'], t['variant']): t for t in results['test']}
    seeds = sorted({s for s, _ in found})
    names = [v['variant'] for v in results['variants']]
    if len(found) != len(seeds) * len(names):
        raise ValueError('Expected every variant for every seed')
    return found, seeds, names


def tables(results):
    """{seed or 'mean': rows}, one row per variant."""
    found, seeds, names = index(results)
    per_seed = {s: {n: summarize(found[(s, n)]) for n in names} for s in seeds}
    out = {}
    for label, source in [*per_seed.items(), ('mean', None)]:
        rows = []
        for n in names:
            if source is None:
                row = {k: float(np.mean([per_seed[s][n][k] for s in seeds])) for k in per_seed[seeds[0]][n]}
                ref = {k: float(np.mean([per_seed[s][REFERENCE][k] for s in seeds])) for k in row}
                finals = [per_seed[s][n]['Final'] for s in seeds]
                sd = float(np.std(finals, ddof=1)) if len(seeds) > 1 else None
            else:
                row, ref, sd = source[n], source[REFERENCE], None
            rows.append({'variant': n, **{k: round(v, 4) for k, v in row.items()},
                         'delta_Avg': round(row['Avg'] - ref['Avg'], 4),
                         'delta_Final': round(row['Final'] - ref['Final'], 4),
                         **({'Final_sd': None if sd is None else round(sd, 4)} if label == 'mean' else {})})
        out[label] = rows
    return out


def diagnostics_rows(results):
    return [{'backbone_seed': t['backbone_seed'], 'variant': t['variant'],
             **{k: round(t['diagnostics'][k], 4) for k in DIAG_KEYS}} for t in results['test']]


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    found, seeds, names = index(results)
    panels = (('Final', 'Final accuracy (all seen classes)'),
              ('Acc_base', 'Base classes'), ('Acc_incremental', 'Incremental classes'))
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 10), sharex=True)
    x = np.arange(len(names))
    for ax, (key, title) in zip(axes, panels):
        values = np.array([[summarize(found[(s, n)])[key] for s in seeds] for n in names])
        colors = [GRAY if n == REFERENCE else BLUE for n in names]
        ax.bar(x, values.mean(axis=1), color=colors, width=0.7, zorder=2)
        for i, row in enumerate(values):
            ax.scatter([i] * len(row), row, s=10, color=INK, zorder=3)
            ax.annotate(f'{row.mean():.2f}', (i, row.mean()), xytext=(0, 14),
                        textcoords='offset points', ha='center', fontsize=8, color=INK)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Accuracy test (%)')
        ax.set_title(title, loc='left', fontsize=10)
        ax.grid(axis='y', color=GRID, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[-1].set_xticks(x, names, rotation=35, ha='right')
    fig.suptitle(f'E5-eigen — chuẩn hóa covariance qua trị riêng (xám = E1; seed {", ".join(map(str, seeds))})',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    path = Path(args.results)
    results = json.loads(path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5-eigen results are incomplete')
    out = Path(args.output_dir) if args.output_dir else path.parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in tables(results).items():
        write_csv(out / f'e5_eigen_table_{label if label == "mean" else f"seed{label}"}.csv', rows)
    write_csv(out / 'e5_eigen_diagnostics.csv', diagnostics_rows(results))
    plot(results, out / 'e5_eigen_figure.png')
    print(f'Wrote report to {out}')


if __name__ == '__main__':
    main()
