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
  e5_figure_seed{S}.png  one figure per seed: test accuracy (not deltas) on all
                         seen classes at every task for shared alpha 0, 0.5, 1 (= E1).
  e5_figure_groups_seed{S}.png  the same split into base and incremental classes.
  e5_figure_pairs_seed{S}.png  all 9 (alpha_base, alpha_inc) pairs as 3x3 grids:
                         Avg, Final, Acc_base and Acc_incremental.
  e5_figure.png, e5_figure_groups.png, e5_figure_pairs.png  averaged over seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
# (alpha, legend label, color) for the figures; gray marks the E1 reference.
SERIES = ((0.0, 'α = 0', '#257de0'), (0.5, 'α = 0,5', '#f47230'),
          (1.0, 'α = 1 (E1)', '#b4b4b4'))
# figure file stem -> (title, panels)
FIGURES = {
    'e5_figure': ('accuracy trên tất cả lớp đã thấy',
                  (('seen_accuracy', 'Tất cả lớp đã thấy'),)),
    'e5_figure_groups': ('accuracy theo nhóm lớp',
                         (('base_accuracy', 'Lớp base (50 lớp của task 0)'),
                          ('incremental_accuracy', 'Lớp incremental (thêm từ task 1 trở đi)'))),
}
E1 = (1.0, 1.0)
VIEWS = {
    'shared': [('shared_a0', (0.0, 0.0)), ('shared_a0.5', (0.5, 0.5))],
    'inc_only': [('inc_a0', (1.0, 0.0)), ('inc_a0.5', (1.0, 0.5))],
}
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


def plot(results, path, stem, seed=None):
    """Accuracy at every task for the shared alphas; seed=None means the seed average."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS})
    found, all_seeds = lookup(results)
    seeds = all_seeds if seed is None else [seed]
    n_tasks = len(results['tasks'])
    sizes = np.cumsum([len(task) for task in results['tasks']])
    what, panels = FIGURES[stem]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 1.2 + 3.6 * len(panels)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    width = 0.27
    for ax, (key, title) in zip(axes, panels):
        for k, (alpha, label, color) in enumerate(SERIES):
            values = np.array([[np.nan if s[key] is None else s[key]
                                for s in found[(sd, alpha, alpha)]['sessions']]
                               for sd in seeds]).mean(axis=0)
            x = np.arange(n_tasks) + (k - 1) * width
            keep = ~np.isnan(values)  # no incremental classes at task 0
            ax.bar(x[keep], values[keep], width=width - 0.02, color=color, label=label, zorder=2)
            for xi, value in zip(x[keep], values[keep]):
                ax.annotate(f'{value:.2f}', (xi, value), xytext=(0, 2),
                            textcoords='offset points', ha='center', va='bottom',
                            fontsize=8, color=INK)
        if key == 'incremental_accuracy':
            ax.text(0, 4, 'chưa có lớp\nincremental', ha='center', color=INK2, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_ylabel('Accuracy test (%)')
        ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[-1].set_xticks(range(n_tasks), [f'T{t}\n({sizes[t]} lớp đã thấy)' for t in range(n_tasks)])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=len(SERIES), frameon=False)
    who = (f'backbone seed {seed}' if seed is not None
           else f'trung bình các seed {", ".join(map(str, seeds))}')
    fig.suptitle(f'E5 — {what} tại từng mốc, một α chung cho mọi lớp\n{who}',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')
    plt.close(fig)


# Last-task metrics shown for every (alpha_base, alpha_inc) pair.
PAIR_METRICS = (('avg_acc', 'Avg Acc (trung bình T0–T5)'), ('final_acc', 'Final Acc (T5)'),
                ('final_base_acc', 'Acc_base ở T5'),
                ('final_incremental_acc', 'Acc_incremental ở T5'))


def plot_pairs(results, path, seed=None):
    """3x3 grid (alpha_base x alpha_inc) per metric; seed=None means the seed average."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    found, all_seeds = lookup(results)
    seeds = all_seeds if seed is None else [seed]
    alphas = sorted({a for _, a, _ in found})
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
    for ax, (key, title) in zip(axes.flat, PAIR_METRICS):
        grid = np.array([[np.mean([found[(s, a, b)][key] for s in seeds]) for b in alphas]
                         for a in alphas])
        # One shared 0-100 scale, so shades are comparable across the four grids.
        ax.imshow(grid, cmap='Blues', vmin=0, vmax=100)
        for i in range(len(alphas)):
            for j in range(len(alphas)):
                ax.text(j, i, f'{grid[i, j]:.2f}', ha='center', va='center', fontsize=11,
                        color='#ffffff' if grid[i, j] > 55 else INK,
                        fontweight='bold' if i == j else 'normal')
        ax.set_xticks(range(len(alphas)), [f'{a:g}' for a in alphas])
        ax.set_yticks(range(len(alphas)), [f'{a:g}' for a in alphas])
        ax.set_xlabel('α incremental')
        ax.set_ylabel('α base')
        ax.set_title(title, loc='left', fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    who = (f'backbone seed {seed}' if seed is not None
           else f'trung bình các seed {", ".join(map(str, seeds))}')
    fig.suptitle(f'E5 — đủ 9 cặp (α base, α incremental), accuracy test (%)\n'
                 f'{who}; số in đậm trên đường chéo = một α chung',
                 x=0.01, ha='left', fontsize=12, color=INK)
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
    for stem in FIGURES:
        plot(results, out / f'{stem}.png', stem)
        for seed in lookup(results)[1]:
            plot(results, out / f'{stem}_seed{seed}.png', stem, seed=seed)
    plot_pairs(results, out / 'e5_figure_pairs.png')
    for seed in lookup(results)[1]:
        plot_pairs(results, out / f'e5_figure_pairs_seed{seed}.png', seed=seed)
    print(f'Wrote E5 report to {out}')


if __name__ == '__main__':
    main()
