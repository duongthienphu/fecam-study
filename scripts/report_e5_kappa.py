"""Tables and figure for E5-eigen step 2 (kappa) from outputs/e5_kappa/results.json.

Outputs (in --output-dir, default <results dir>/report):
  e5_kappa_table_seed{S}.csv  one row per run (variant x kappa, plus kappa_natural):
                              accuracy on seen classes at T0..T5, Avg, Final,
                              Acc_base, Acc_incremental and the change vs kappa = 1.
  e5_kappa_table_mean.csv     the same averaged over seeds.
  e5_kappa_selection.csv      kappa chosen on the selection seed (highest Final on
                              the grid), then the result of that kappa on every seed
                              next to the seed's own natural kappa.
  e5_kappa_figure.png         Final, Acc_base, Acc_incremental vs kappa per variant
                              and seed; dashed lines mark each seed's natural kappa.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

INK, GRID = '#191919', '#e7e7e7'
SEED_COLORS = ('#257de0', '#f47230', '#1a9e6b', '#8a5cc2')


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
    found = {(t['backbone_seed'], t['run']): t for t in results['test']}
    seeds = sorted({s for s, _ in found})
    variants = [v['variant'] for v in results['variants']]
    return found, seeds, variants, list(results['kappas'])


def grid_runs(variant, kappas):
    return [f'{variant}__k{k:g}' for k in kappas] + [f'{variant}__knatural']


def tables(results):
    found, seeds, variants, kappas = index(results)
    per_seed = {s: {} for s in seeds}
    for s in seeds:
        for v in variants:
            for run in grid_runs(v, kappas):
                per_seed[s][run] = (found[(s, run)]['variant'], found[(s, run)]['kappa'],
                                    summarize(found[(s, run)]))
    out = {}
    for label in [*seeds, 'mean']:
        rows = []
        for v in variants:
            ref_run = f'{v}__k1'
            for run in grid_runs(v, kappas):
                if label == 'mean':
                    kappa = float(np.mean([per_seed[s][run][1] for s in seeds]))
                    stat = {k: float(np.mean([per_seed[s][run][2][k] for s in seeds]))
                            for k in per_seed[seeds[0]][run][2]}
                    ref = {k: float(np.mean([per_seed[s][ref_run][2][k] for s in seeds]))
                           for k in stat}
                else:
                    _, kappa, stat = per_seed[label][run]
                    ref = per_seed[label][ref_run][2]
                rows.append({'variant': v, 'run': run, 'kappa': round(kappa, 4),
                             **{k: round(x, 4) for k, x in stat.items()},
                             'delta_Avg': round(stat['Avg'] - ref['Avg'], 4),
                             'delta_Final': round(stat['Final'] - ref['Final'], 4)})
        out[label] = rows
    return out


def selection(results, select_seed=None):
    """Pick kappa on one seed (highest Final on the grid), report it on all seeds."""
    found, seeds, variants, kappas = index(results)
    select_seed = seeds[0] if select_seed is None else select_seed
    rows = []
    for v in variants:
        best = max(kappas, key=lambda k: found[(select_seed, f'{v}__k{k:g}')]['final_acc'])
        for s in seeds:
            base, chosen = found[(s, f'{v}__k1')], found[(s, f'{v}__k{best:g}')]
            nat = found[(s, f'{v}__knatural')]
            rows.append({
                'variant': v, 'selected_on_seed': select_seed, 'selected_kappa': best,
                'backbone_seed': s, 'is_selection_seed': s == select_seed,
                'Final_kappa1': round(base['final_acc'], 4),
                'Final_selected': round(chosen['final_acc'], 4),
                'delta_Final_selected': round(chosen['final_acc'] - base['final_acc'], 4),
                'delta_Avg_selected': round(chosen['avg_acc'] - base['avg_acc'], 4),
                'Acc_base_selected': round(chosen['final_base_acc'], 4),
                'Acc_incremental_selected': round(chosen['final_incremental_acc'], 4),
                'natural_kappa': round(nat['kappa'], 4),
                'delta_Final_natural': round(nat['final_acc'] - base['final_acc'], 4)})
    return rows


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    found, seeds, variants, kappas = index(results)
    panels = (('final_acc', 'Final (all seen)'), ('final_base_acc', 'Acc_base'),
              ('final_incremental_acc', 'Acc_incremental'))
    fig, axes = plt.subplots(len(variants), len(panels), figsize=(15, 4.2 * len(variants)),
                             squeeze=False)
    for r, v in enumerate(variants):
        for c, (key, title) in enumerate(panels):
            ax = axes[r][c]
            for color, s in zip(SEED_COLORS, seeds):
                ax.plot(kappas, [found[(s, f'{v}__k{k:g}')][key] for k in kappas], marker='o',
                        ms=4, color=color, label=f'seed {s}', zorder=3)
                ax.axvline(found[(s, f'{v}__knatural')]['kappa'], color=color, ls='--',
                           lw=1, zorder=2)
            ax.set_title(f'{v}: {title}', loc='left', fontsize=10)
            ax.set_xlabel('κ (chia d² của lớp base)')
            ax.set_ylabel('Accuracy test (%)')
            ax.grid(color=GRID, zorder=0)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if r == 0 and c == 0:
                ax.legend(frameon=False)
    fig.suptitle('E5-eigen bước 2 — hiệu chỉnh κ cho lớp base (đường đứt = κ đo được của từng seed)',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='#ffffff')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results')
    parser.add_argument('--output-dir')
    parser.add_argument('--select-seed', type=int, help='default: the first seed')
    args = parser.parse_args(argv)
    path = Path(args.results)
    results = json.loads(path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5-kappa results are incomplete')
    out = Path(args.output_dir) if args.output_dir else path.parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in tables(results).items():
        write_csv(out / f'e5_kappa_table_{label if label == "mean" else f"seed{label}"}.csv', rows)
    write_csv(out / 'e5_kappa_selection.csv', selection(results, args.select_seed))
    plot(results, out / 'e5_kappa_figure.png')
    print(f'Wrote report to {out}')


if __name__ == '__main__':
    main()
