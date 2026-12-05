"""Tables and figure for E5-eigen step 3 (alpha x gamma sweep).

Outputs (in --output-dir, default <results dir>/report):
  e5_sweep_table_seed{S}.csv  one row per run: alpha, gamma, accuracy at T0..T5,
                              Avg, Final, Acc_base, Acc_incremental and the change
                              vs E1 (diag, alpha = 1, gamma = 1).
  e5_sweep_table_mean.csv     the same averaged over seeds, with the sample SD of Final.
  e5_sweep_selection.csv      best run on the selection seed (highest Final), then
                              that same run on every seed.
  e5_sweep_figure.png         Final over the alpha x gamma grid (diag) and over
                              gamma (volume), seed mean; numbers are Final in %.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REFERENCE = 'diag__a1_g1'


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
    runs = [t['run'] for t in results['test'] if t['backbone_seed'] == seeds[0]]
    if REFERENCE not in runs or len(found) != len(seeds) * len(runs):
        raise ValueError('Expected the E1 reference and every run for every seed')
    return found, seeds, runs


def tables(results):
    found, seeds, runs = index(results)
    meta = {r: found[(seeds[0], r)] for r in runs}
    out = {}
    for label in [*seeds, 'mean']:
        rows = []
        for run in runs:
            use = seeds if label == 'mean' else [label]
            stats = [summarize(found[(s, run)]) for s in use]
            refs = [summarize(found[(s, REFERENCE)]) for s in use]
            stat = {k: float(np.mean([d[k] for d in stats])) for k in stats[0]}
            ref = {k: float(np.mean([d[k] for d in refs])) for k in stat}
            row = {'run': run, 'variant': meta[run]['variant'], 'alpha': meta[run]['alpha'],
                   'gamma': meta[run]['gamma'], **{k: round(v, 4) for k, v in stat.items()},
                   'delta_Avg': round(stat['Avg'] - ref['Avg'], 4),
                   'delta_Final': round(stat['Final'] - ref['Final'], 4)}
            if label == 'mean':
                finals = [d['Final'] for d in stats]
                row['Final_sd'] = round(float(np.std(finals, ddof=1)), 4) if len(finals) > 1 else None
            rows.append(row)
        out[label] = rows
    return out


def selection(results, select_seed=None):
    found, seeds, runs = index(results)
    select_seed = seeds[0] if select_seed is None else select_seed
    rows = []
    for variant in sorted({found[(select_seed, r)]['variant'] for r in runs}):
        pool = [r for r in runs if found[(select_seed, r)]['variant'] == variant]
        best = max(pool, key=lambda r: found[(select_seed, r)]['final_acc'])
        for s in seeds:
            chosen, ref = found[(s, best)], found[(s, REFERENCE)]
            rows.append({'variant': variant, 'selected_on_seed': select_seed, 'selected_run': best,
                         'backbone_seed': s, 'is_selection_seed': s == select_seed,
                         'Final_E1': round(ref['final_acc'], 4),
                         'Final_selected': round(chosen['final_acc'], 4),
                         'delta_Final': round(chosen['final_acc'] - ref['final_acc'], 4),
                         'delta_Avg': round(chosen['avg_acc'] - ref['avg_acc'], 4),
                         'Acc_base': round(chosen['final_base_acc'], 4),
                         'Acc_incremental': round(chosen['final_incremental_acc'], 4)})
    return rows


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    found, seeds, runs = index(results)
    alphas, gammas = results['alphas'], results['gammas']

    def mean_final(variant, alpha, gamma):
        name = f'{variant}__a{"-" if alpha is None else format(alpha, "g")}_g{gamma:g}'
        return float(np.mean([found[(s, name)]['final_acc'] for s in seeds]))

    grid = np.array([[mean_final('diag', a, g) for a in alphas] for g in gammas])
    ref = mean_final('diag', 1.0, 1.0)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1.5, 1]})
    image = ax.imshow(grid - ref, cmap='RdBu', vmin=-abs(grid - ref).max(),
                      vmax=abs(grid - ref).max(), aspect='auto', origin='lower')
    for i in range(len(gammas)):
        for j in range(len(alphas)):
            ax.text(j, i, f'{grid[i, j]:.1f}', ha='center', va='center', fontsize=9)
    ax.set_xticks(range(len(alphas)), [f'{a:g}' for a in alphas])
    ax.set_yticks(range(len(gammas)), [f'{g:g}' for g in gammas])
    ax.set_xlabel('α (chuẩn hóa đường chéo)')
    ax.set_ylabel('γ (shrinkage)')
    ax.set_title(f'Final (%), E1 diag: α=1, γ=1 là {ref:.2f}; màu = chênh so với E1', loc='left', fontsize=10)
    fig.colorbar(image, ax=ax, label='Δ Final (điểm %)')
    bx.plot(gammas, [mean_final('volume', None, g) for g in gammas], marker='o', color='#257de0',
            label='volume')
    bx.plot(gammas, [mean_final('diag', 1.0, g) for g in gammas], marker='o', color='#b4b4b4',
            label='E1 (α=1)')
    bx.set_xscale('log', base=2)
    bx.set_xlabel('γ')
    bx.set_ylabel('Final (%)')
    bx.set_title('Theo γ', loc='left', fontsize=10)
    bx.legend(frameon=False)
    bx.grid(color='#e7e7e7')
    for side in ('top', 'right'):
        bx.spines[side].set_visible(False)
    fig.suptitle(f'E5-eigen bước 3 — quét α và γ (trung bình seed {", ".join(map(str, seeds))})',
                 x=0.01, ha='left', fontsize=12)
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
        raise ValueError('E5-sweep results are incomplete')
    out = Path(args.output_dir) if args.output_dir else path.parent / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in tables(results).items():
        write_csv(out / f'e5_sweep_table_{label if label == "mean" else f"seed{label}"}.csv', rows)
    write_csv(out / 'e5_sweep_selection.csv', selection(results, args.select_seed))
    plot(results, out / 'e5_sweep_figure.png')
    print(f'Wrote report to {out}')


if __name__ == '__main__':
    main()
