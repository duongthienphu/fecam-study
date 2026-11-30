"""Build E5 tables and the gain/loss figure from outputs/e5/results.json.

Two views of the alpha grid, each compared against alpha=(1, 1), which is the
E1 classwise setting (E3 for training seeds 2 and 3):
  shared    MAIN. One alpha for all classes: (a, a)
  inc_only  supplementary. Base keeps alpha=1, incremental classes use a: (1, a);
            task 0 is identical to E1 by construction.

Outputs (in --output-dir, default <results dir>/report):
  e5_table_seed{S}.csv   MAIN, one table per seed (shared alpha): accuracy on all
                         seen classes at every task plus their mean (Avg), with
                         delta vs E1.
  e5_table_mean.csv      the main table averaged over the seeds.
  e5_supp_inc_only_{seed{S},mean}.csv  the same tables for the inc_only view.
  e5_test_long.csv       all 9 pairs x seeds x tasks with Acc_base,
                         Acc_incremental and Acc on all seen classes.
  e5_test_per_class.csv  per-class accuracy at the last task and delta vs E1.
  e5_figure_seed{S}.png  one figure per seed: per-class change vs E1 at the last
                         task, grouped by the task a class was introduced in
                         (task 0 = base); dots are classes.
  e5_figure.png          the same averaged over the seeds; dots are seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SERIES = {0.0: '#257de0', 0.5: '#f47230'}
E1 = (1.0, 1.0)
VIEWS = {
    'shared': [('shared_a0', (0.0, 0.0)), ('shared_a0.5', (0.5, 0.5))],
    'inc_only': [('inc_a0', (1.0, 0.0)), ('inc_a0.5', (1.0, 0.5))],
}
VIEW_TITLES = {'shared': 'Chính — một α chung cho mọi lớp: (α, α)',
               'inc_only': 'Phụ — base giữ α = 1, chỉ đổi lớp incremental: (1, α)'}
TABLE_PREFIX = {'shared': 'e5_table', 'inc_only': 'e5_supp_inc_only'}


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def r(value):
    return None if value is None else round(value, 4)


def lookup(results):
    found = {(t['backbone_seed'], t['alpha_base'], t['alpha_inc']): t for t in results['test']}
    seeds = sorted({seed for seed, _, _ in found})
    if len(found) != len(results['test']) or len(found) != 9 * len(seeds):
        raise ValueError('Expected exactly 9 alpha pairs per seed')
    return found, seeds


def seen_curve(result):
    """Accuracy on seen classes at each task, followed by their mean."""
    values = [s['seen_accuracy'] for s in result['sessions']]
    return values + [float(np.mean(values))]


def table_rows(tasks, curves, columns):
    """curves: {(alpha_base, alpha_inc): [task 0..T, Avg]}"""
    n_tasks = len(tasks)
    sizes = np.cumsum([len(task) for task in tasks])
    rows = []
    for i in range(n_tasks + 1):
        row = {'task': f'T{i}' if i < n_tasks else 'Avg',
               'classes_seen': int(sizes[i]) if i < n_tasks else '',
               'E1_a1': r(curves[E1][i])}
        for name, pair in columns:
            row[name] = r(curves[pair][i])
            row[f'delta_{name}'] = r(curves[pair][i] - curves[E1][i])
        rows.append(row)
    return rows


def tables(results, view='shared'):
    """Return {seed or 'mean': rows} for one view."""
    found, seeds = lookup(results)
    pairs = [E1] + [pair for columns in VIEWS.values() for _, pair in columns]
    per_seed = {seed: {p: seen_curve(found[(seed, *p)]) for p in pairs} for seed in seeds}
    out = {seed: table_rows(results['tasks'], per_seed[seed], VIEWS[view]) for seed in seeds}
    mean = {p: np.mean([per_seed[s][p] for s in seeds], axis=0).tolist() for p in pairs}
    out['mean'] = table_rows(results['tasks'], mean, VIEWS[view])
    return out


def long_rows(results):
    rows = []
    for t in results['test']:
        for s in t['sessions']:
            rows.append({'backbone_seed': t['backbone_seed'], 'alpha_base': t['alpha_base'],
                         'alpha_inc': t['alpha_inc'], 'task': s['task'],
                         'classes_seen': s['classes_seen'],
                         'acc_base': r(s['base_accuracy']),
                         'acc_incremental': r(s['incremental_accuracy']),
                         'acc_seen': r(s['seen_accuracy'])})
    return rows


def per_class_rows(results):
    found, seeds = lookup(results)
    names, order = results.get('class_names'), results['class_order']
    task_of = {c: i for i, task in enumerate(results['tasks']) for c in task}
    rows = []
    for seed in seeds:
        e1 = found[(seed, *E1)]['sessions'][-1]['per_class_accuracy']
        for view, columns in VIEWS.items():
            for _, pair in columns:
                other = found[(seed, *pair)]['sessions'][-1]['per_class_accuracy']
                for class_id in sorted(e1, key=int):
                    c = int(class_id)
                    rows.append({
                        'backbone_seed': seed, 'view': view, 'alpha_base': pair[0],
                        'alpha_inc': pair[1], 'class_id': c, 'original_class_id': order[c],
                        'class_name': names[order[c]] if names else '',
                        'introduced_task': task_of[c],
                        'group': 'base' if task_of[c] == 0 else 'incremental',
                        'acc_e1': r(e1[class_id]), 'acc': r(other[class_id]),
                        'delta_pp': r(other[class_id] - e1[class_id])})
    return rows


def plot(results, class_rows, path, seed=None):
    """seed=None: mean over seeds (dots = seeds); else that seed (dots = classes)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS})
    _, all_seeds = lookup(results)
    seeds = all_seeds if seed is None else [seed]
    n_tasks = len(results['tasks'])
    deltas = {}
    for row in class_rows:
        # The incremental alpha identifies the series inside each view.
        key = (row['view'], row['alpha_inc'], row['backbone_seed'], row['introduced_task'])
        deltas.setdefault(key, []).append(row['delta_pp'])
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True, sharey=True)
    width = 0.36
    for ax, (view, columns) in zip(axes, VIEWS.items()):
        for k, (_, pair) in enumerate(columns):
            a = pair[1]
            values = np.array([[np.mean(deltas[(view, a, seed, t)]) for t in range(n_tasks)]
                               for seed in seeds])
            x = np.arange(n_tasks) + (k - 0.5) * (width + 0.04)
            mean = values.mean(axis=0)
            ax.bar(x, mean, width=width, color=SERIES[a], label=f'α = {a:g}', zorder=2)
            if seed is None:
                for seed_values in values:
                    ax.scatter(x, seed_values, s=12, color=INK, linewidths=0, alpha=0.6,
                               zorder=3)
            else:
                jitter = np.random.RandomState(0)
                for t in range(n_tasks):
                    points = deltas[(view, a, seed, t)]
                    ax.scatter(x[t] + jitter.uniform(-0.35, 0.35, len(points)) * width, points,
                               s=8, color=INK, linewidths=0, alpha=0.3, zorder=3)
            for xi, m in zip(x, mean):
                ax.annotate(f'{m:+.1f}', (xi, m), xytext=(0, 5 if m >= 0 else -13),
                            textcoords='offset points', ha='center', fontsize=8, color=INK,
                            zorder=4, bbox={'facecolor': '#ffffff', 'edgecolor': 'none',
                                            'alpha': 0.85, 'pad': 1})
        ax.axhline(0, color=INK2, linewidth=1, zorder=1)
        ax.set_title(VIEW_TITLES[view], loc='left', fontsize=10)
        ax.set_ylabel('Δ so với E1 (điểm %)')
        ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
        ax.margins(y=0.15)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc='best')
    axes[-1].set_xticks(range(n_tasks),
                        ['Base\n(task 0)'] + [f'Inc\ntask {t}' for t in range(1, n_tasks)])
    fig.suptitle('E5 — nhóm lớp được lợi (>0) / bị giảm (<0) so với E1 (α = 1) ở task cuối\n'
                 + (f'cột = trung bình các seed {", ".join(map(str, seeds))}; chấm = từng seed'
                    if seed is None else
                    f'backbone seed {seed}: cột = trung bình nhóm lớp; chấm = từng lớp'),
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='outputs/e5/results.json')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    results = json.loads(Path(args.results).read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5 results are incomplete')
    out = Path(args.output_dir) if args.output_dir else Path(args.results).parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for view, prefix in TABLE_PREFIX.items():
        for key, rows in tables(results, view).items():
            suffix = 'mean' if key == 'mean' else f'seed{key}'
            write_csv(out / f'{prefix}_{suffix}.csv', rows)
    classes = per_class_rows(results)
    write_csv(out / 'e5_test_long.csv', long_rows(results))
    write_csv(out / 'e5_test_per_class.csv', classes)
    plot(results, classes, out / 'e5_figure.png')
    for seed in lookup(results)[1]:
        plot(results, classes, out / f'e5_figure_seed{seed}.png', seed=seed)
    print(f'Wrote E5 report to {out}')


if __name__ == '__main__':
    main()
