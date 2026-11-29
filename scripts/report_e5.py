"""Build E5 tables and the gain/loss figure from outputs/e5/results.json.

Outputs (in --output-dir, default <results dir>/report):
  e5_validation.csv  9 pairs per (backbone seed, split seed) + mean over splits;
                     shared_control=True marks the 3 equal-level controls.
  e5_test.csv        best shared level vs best pair on test, one row per
                     (split seed, config, task): Acc_base, Acc_incremental,
                     Acc on all seen classes (Final Acc at task 5).
  e5_test_per_class.csv  per-class test accuracy at the last task, both configs.
  e5_figure.png      (a) validation Final Acc for the 9 pairs, (b) per-class
                     test change (pair - shared) grouped by the task a class
                     was introduced in (task 0 = base).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GAIN, LOSS, NEUTRAL = '#257de0', '#ec4647', '#9c9c9c'


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def r(value):
    return None if value is None else round(value, 4)


def validation_rows(results):
    chosen = {}
    for s in results['selection']:
        for role in ('shared', 'pair'):
            key = (s['backbone_seed'], s['split_seed'], *s[role])
            chosen[key] = '+'.join(filter(None, [chosen.get(key), f'best_{role}']))
    rows, groups = [], {}
    for v in results['validation']:
        key = (v['backbone_seed'], v['split_seed'], v['alpha_base'], v['alpha_inc'])
        row = {'backbone_seed': key[0], 'split_seed': key[1], 'alpha_base': key[2],
               'alpha_inc': key[3], 'shared_control': v['shared_control'],
               'final_acc': r(v['final_acc']), 'final_base_acc': r(v['final_base_acc']),
               'final_incremental_acc': r(v['final_incremental_acc']),
               'avg_acc': r(v['avg_acc']), 'selected_as': chosen.get(key, '')}
        rows.append(row)
        groups.setdefault((key[0], key[2], key[3]), []).append(row)
    for (seed, bb, bi), members in sorted(groups.items()):
        mean = {'backbone_seed': seed, 'split_seed': 'mean', 'alpha_base': bb, 'alpha_inc': bi,
                'shared_control': bb == bi, 'selected_as': ''}
        for metric in ('final_acc', 'final_base_acc', 'final_incremental_acc', 'avg_acc'):
            mean[metric] = r(float(np.mean([m[metric] for m in members])))
        rows.append(mean)
    return rows


def test_lookup(results):
    return {(t['backbone_seed'], t['alpha_base'], t['alpha_inc']): t for t in results['test']}


def test_rows(results):
    lookup, rows = test_lookup(results), []
    for s in results['selection']:
        for role in ('shared', 'pair'):
            t = lookup[(s['backbone_seed'], *s[role])]
            for session in t['sessions']:
                rows.append({
                    'backbone_seed': s['backbone_seed'], 'split_seed': s['split_seed'],
                    'config': f'best_{role}', 'alpha_base': s[role][0], 'alpha_inc': s[role][1],
                    'task': session['task'], 'classes_seen': session['classes_seen'],
                    'acc_base': r(session['base_accuracy']),
                    'acc_incremental': r(session['incremental_accuracy']),
                    'acc_seen': r(session['seen_accuracy']),
                    'avg_acc_over_tasks': r(t['avg_acc']),
                })
    return rows


def per_class_rows(results):
    lookup, rows = test_lookup(results), []
    names = results.get('class_names')
    order = results['class_order']
    task_of = {c: i for i, task in enumerate(results['tasks']) for c in task}
    for s in results['selection']:
        shared = lookup[(s['backbone_seed'], *s['shared'])]['sessions'][-1]['per_class_accuracy']
        pair = lookup[(s['backbone_seed'], *s['pair'])]['sessions'][-1]['per_class_accuracy']
        for class_id in sorted(shared, key=int):
            c = int(class_id)
            rows.append({
                'backbone_seed': s['backbone_seed'], 'split_seed': s['split_seed'],
                'class_id': c, 'original_class_id': order[c],
                'class_name': names[order[c]] if names else '',
                'introduced_task': task_of[c], 'group': 'base' if task_of[c] == 0 else 'incremental',
                'acc_best_shared': r(shared[class_id]), 'acc_best_pair': r(pair[class_id]),
                'delta_pp': r(pair[class_id] - shared[class_id]),
            })
    return rows


def plot(results, val_rows, class_rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS})
    fig, (ax_val, ax_delta) = plt.subplots(1, 2, figsize=(12, 4.6),
                                           gridspec_kw={'width_ratios': [1, 1.7]})
    seed = results['selection'][0]['backbone_seed']
    means = {(m['alpha_base'], m['alpha_inc']): m for m in val_rows
             if m['split_seed'] == 'mean' and m['backbone_seed'] == seed}
    alphas = sorted({b for b, _ in means})
    grid = np.array([[means[(bb, bi)]['final_acc'] for bi in alphas] for bb in alphas])
    image = ax_val.imshow(grid, cmap='Blues', vmin=grid.min() - (np.ptp(grid) or 1) * 0.3)
    for i, bb in enumerate(alphas):
        for j, bi in enumerate(alphas):
            light = image.norm(grid[i, j]) > 0.6
            ax_val.text(j, i, f'{grid[i, j]:.2f}' + ('\n(chung)' if bb == bi else ''),
                        ha='center', va='center', fontsize=9,
                        color='#ffffff' if light else INK)
    ax_val.set_xticks(range(len(alphas)), [str(b) for b in alphas])
    ax_val.set_yticks(range(len(alphas)), [str(b) for b in alphas])
    ax_val.set_xlabel('α incremental')
    ax_val.set_ylabel('α base')
    ax_val.set_title(f'(a) Validation Final Acc (%), trung bình {len(results["selection"])} lần chia',
                     loc='left', fontsize=10)
    for spine in ax_val.spines.values():
        spine.set_visible(False)

    # (b) mean per-class delta across split seeds, grouped by introduced task.
    deltas = {}
    for row in class_rows:
        deltas.setdefault(row['class_id'], []).append(row['delta_pp'])
    task_of = {c: i for i, task in enumerate(results['tasks']) for c in task}
    n_tasks = len(results['tasks'])
    rng = np.random.RandomState(0)
    for t in range(n_tasks):
        values = np.array([np.mean(v) for c, v in deltas.items() if task_of[c] == t])
        mean = values.mean()
        color = GAIN if mean > 0 else LOSS if mean < 0 else NEUTRAL
        ax_delta.bar(t, mean, width=0.6, color=color, zorder=2)
        ax_delta.scatter(t + rng.uniform(-0.22, 0.22, len(values)), values, s=10,
                         color=INK2, alpha=0.45, linewidths=0, zorder=3)
        if mean != 0:
            ax_delta.annotate(f'{mean:+.2f}', (t, mean), xytext=(0, 6 if mean >= 0 else -14),
                              textcoords='offset points', ha='center', fontsize=9, color=INK)
    ax_delta.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax_delta.set_xticks(range(n_tasks), ['Base\n(task 0)'] + [f'Inc\ntask {t}' for t in range(1, n_tasks)])
    ax_delta.set_ylabel('Δ accuracy test (điểm %)')
    ax_delta.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
    for side in ('top', 'right'):
        ax_delta.spines[side].set_visible(False)
    picks = sorted({(tuple(s['shared']), tuple(s['pair'])) for s in results['selection']})
    subtitle = '; '.join(f'cặp riêng {p} − mức chung {sh}' for sh, p in picks)
    ax_delta.set_title(f'(b) Thay đổi theo lớp ở task cuối: {subtitle}\n'
                       'cột = trung bình nhóm (xanh: lợi, đỏ: giảm), chấm = từng lớp',
                       loc='left', fontsize=10)
    if all(p == sh for sh, p in picks):
        ax_delta.text(0.5, 0.8, 'Cặp riêng tốt nhất trùng mức chung → Δ = 0 cho mọi lớp',
                      transform=ax_delta.transAxes, ha='center', color=INK2,
                      bbox={'facecolor': '#ffffff', 'edgecolor': 'none'})
    fig.suptitle(f'E5 — chuẩn hóa covariance riêng cho lớp base / incremental '
                 f'(backbone seed {seed})', x=0.01, ha='left', fontsize=12, color=INK)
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
    if len({s['backbone_seed'] for s in results['selection']}) != 1:
        raise ValueError('The figure assumes one backbone checkpoint')
    out = Path(args.output_dir) if args.output_dir else Path(args.results).parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    val = validation_rows(results)
    classes = per_class_rows(results)
    write_csv(out / 'e5_validation.csv', val)
    write_csv(out / 'e5_test.csv', test_rows(results))
    write_csv(out / 'e5_test_per_class.csv', classes)
    plot(results, val, classes, out / 'e5_figure.png')
    print(f'Wrote E5 report to {out}')


if __name__ == '__main__':
    main()
