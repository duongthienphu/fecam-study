"""Tables and figures for E5b (backbone on 20 base classes vs the E5 B50 backbones).

Outputs (in --output-dir, default <results dir>/report):
  e5b_table_seed{S}.csv  one table per seed: every metric at T0-T5 for B50 (100
                         classes), B50@70 (E5 backbone on B20's 70 classes), B20, and
                         B20 - B50@70 (the backbone effect alone), per shared alpha.
  e5b_table_mean.csv     the same averaged over seeds, with sample SD columns.
  e5b_long.csv           every backbone x seed x alpha x task x metric.
  e5b_per_class.csv      per-class accuracy at the last task, B50, B50@70, B20 (alpha = 1).
  e5b_figure_seed{S}.png, e5b_figure.png   alpha = 1 (E1 setting): accuracy at each
                         task, B50 / B50@70 / B20, on all seen classes, the 20 shared base
                         classes and the 50 incremental classes.
  e5b_figure_alpha_seed{S}.png, e5b_figure_alpha.png  the same for all three alphas.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BACKBONES = (('B50', 'B50 (E5, 100 lớp)', '#b4b4b4'),
             ('B50@70', 'B50, cùng 70 lớp với B20', '#191919'),
             ('B20', 'B20 (70 lớp)', '#257de0'))
DELTA = ('B20', 'B50@70')  # same classes and classifier: only the backbone differs
ALPHA_COLORS = {0.0: '#257de0', 0.5: '#f47230', 1.0: '#191919'}
TABLE_METRICS = ('acc_seen', 'acc_shared_base', 'acc_inc', 'within_shared_base', 'within_inc',
                 'base_to_inc', 'inc_to_base', 'group_known')
PANELS = (('acc_seen', 'Tất cả lớp đã thấy (B50: 50 + 10t lớp; B50@70 và B20: 20 + 10t lớp)'),
          ('acc_shared_base', '20 lớp base chung (base của B20, một phần base của B50)'),
          ('acc_inc', '50 lớp incremental chung (task 1–5 của E5)'))


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def r(value):
    return None if value is None or np.isnan(value) else round(float(value), 2)


def index(results):
    runs = {(run['backbone'], run['seed'], run['alpha']): run['sessions']
            for run in results['runs']}
    seeds = sorted(set.intersection(*({seed for name, seed, _ in runs if name == b}
                                      for b, _, _ in BACKBONES)))
    if not seeds:
        raise ValueError('Need at least one seed with both B20 and B50 runs')
    return runs, seeds


def curve(runs, name, seeds, alpha, metric):
    """Seed-mean values at every task (NaN where undefined, e.g. incremental at T0)."""
    values = np.array([[np.nan if s[metric] is None else s[metric]
                        for s in runs[(name, seed, alpha)]] for seed in seeds], dtype=float)
    return values


def tables(results, seeds=None):
    runs, all_seeds = index(results)
    seeds = all_seeds if seeds is None else seeds
    n_tasks = len(results['tasks']['B20'])
    rows = []
    for alpha in results['alphas']:
        for metric in TABLE_METRICS:
            per = {name: curve(runs, name, seeds, alpha, metric) for name, _, _ in BACKBONES}
            per[f'{DELTA[0]} - {DELTA[1]}'] = per[DELTA[0]] - per[DELTA[1]]
            for name, values in per.items():
                row = {'alpha': alpha, 'metric': metric, 'backbone': name}
                row.update({f'T{t}': r(np.mean(values[:, t])) for t in range(n_tasks)})
                if metric == 'acc_seen':
                    row['Avg'] = r(values.mean())
                if len(seeds) > 1:
                    row.update({f'T{t}_std': r(np.std(values[:, t], ddof=1))
                                for t in range(n_tasks)})
                rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    return [{k: row.get(k) for k in keys} for row in rows]


def long_rows(results):
    rows = []
    for run in results['runs']:
        for s in run['sessions']:
            rows.append({'backbone': run['backbone'], 'seed': run['seed'], 'alpha': run['alpha'],
                         'task': s['task'], 'classes_seen': s['classes_seen'],
                         **{m: r(np.nan if s[m] is None else s[m]) for m in
                            ('acc_seen', 'acc_base', *TABLE_METRICS[1:])}})
    return rows


def per_class_rows(results, alpha=1.0):
    runs, seeds = index(results)
    names, shared = results['class_names'], set(results['shared_base'])
    b50_base = set(results['tasks']['B50'][0])
    rows = []
    for cls in sorted({c for task in results['tasks']['B50'] for c in task}):
        group = ('shared_base' if cls in shared else 'b50_only_base' if cls in b50_base
                 else 'incremental')
        row = {'class_id': cls, 'class_name': names[cls], 'group': group}
        for name, _, _ in BACKBONES:
            values = [runs[(name, seed, alpha)][-1]['per_class_accuracy'].get(str(cls))
                      for seed in seeds]
            row[name] = None if values[0] is None else r(np.mean(values))
        row['B20 - B50@70'] = None if row['B20'] is None else r(row['B20'] - row['B50@70'])
        rows.append(row)
    return rows


def _style(plt):
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS})


def _finish(fig, axes, n_tasks, title, path):
    for ax, (_, panel_title) in zip(axes, PANELS):
        ax.set_ylim(0, 100)
        ax.set_title(panel_title, loc='left', fontsize=10)
        ax.set_ylabel('Accuracy test (%)')
        ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[-1].set_xticks(range(n_tasks), [f'T{t}' for t in range(n_tasks)])
    axes[-1].set_xlabel('Mốc (task)')
    fig.suptitle(title, x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')


def who(seed, seeds):
    return (f'backbone seed {seed}' if seed is not None
            else f'trung bình các seed {", ".join(map(str, seeds))}')


def plot_bars(results, path, seed=None, alpha=1.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    _style(plt)
    runs, all_seeds = index(results)
    seeds = all_seeds if seed is None else [seed]
    n_tasks = len(results['tasks']['B20'])
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(14, 11), sharex=True)
    width = 0.28
    for ax, (metric, _) in zip(axes, PANELS):
        for k, (name, label, color) in enumerate(BACKBONES):
            values = curve(runs, name, seeds, alpha, metric).mean(axis=0)
            x = np.arange(n_tasks) + (k - 1) * width
            keep = ~np.isnan(values)
            ax.bar(x[keep], values[keep], width=width - 0.03, color=color, label=label, zorder=2)
            for xi, value in zip(x[keep], values[keep]):
                ax.annotate(f'{value:.1f}', (xi, value), xytext=(0, 2), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7.5, color=INK)
        if metric == 'acc_inc':
            ax.text(0, 4, 'chưa có lớp\nincremental', ha='center', color=INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=3, frameon=False)
    _finish(fig, axes, n_tasks, f'E5b — backbone huấn luyện trên 20 vs 50 lớp base, '
            f'α = {alpha:g} (cấu hình E1)\n{who(seed, seeds)}', path)
    plt.close(fig)


def plot_alpha_lines(results, path, seed=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    _style(plt)
    runs, all_seeds = index(results)
    seeds = all_seeds if seed is None else [seed]
    n_tasks = len(results['tasks']['B20'])
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(12, 11), sharex=True)
    for ax, (metric, _) in zip(axes, PANELS):
        for alpha in results['alphas']:
            for name, style in (('B50@70', '-'), ('B20', '--')):
                values = curve(runs, name, seeds, alpha, metric).mean(axis=0)
                ax.plot(range(n_tasks), values, style, marker='o', markersize=4,
                        color=ALPHA_COLORS.get(alpha, INK2), label=f'{name}, α = {alpha:g}',
                        zorder=2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=3, frameon=False, fontsize=9)
    _finish(fig, axes, n_tasks, 'E5b — cùng 70 lớp: backbone B50 (liền) vs B20 (đứt), '
            'α chung 0; 0,5; 1\n'
            + who(seed, seeds), path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    results_path = Path(args.results)
    results = json.loads(results_path.read_text(encoding='utf-8'))
    out = Path(args.output_dir) if args.output_dir else results_path.parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    _, seeds = index(results)
    for seed in seeds:
        write_csv(out / f'e5b_table_seed{seed}.csv', tables(results, [seed]))
        plot_bars(results, out / f'e5b_figure_seed{seed}.png', seed=seed)
        plot_alpha_lines(results, out / f'e5b_figure_alpha_seed{seed}.png', seed=seed)
    write_csv(out / 'e5b_table_mean.csv', tables(results))
    write_csv(out / 'e5b_long.csv', long_rows(results))
    write_csv(out / 'e5b_per_class.csv', per_class_rows(results))
    plot_bars(results, out / 'e5b_figure.png')
    plot_alpha_lines(results, out / 'e5b_figure_alpha.png')
    print(f'Wrote E5b report to {out}')


if __name__ == '__main__':
    main()
