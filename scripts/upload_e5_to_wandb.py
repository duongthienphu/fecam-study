"""Upload E5 to W&B in the style of E2 (Table 4): three runs in group "E5".

Parts (--parts, default all), one run each:
  table    "E5-1-alpha-pairs-results": alpha_pairs with all 9 (alpha_base, alpha_inc)
           pairs x 3 seeds, using E2's column names plus Acc_base,
           Acc_incremental and the change vs alpha=(1, 1); alpha_pairs_mean holds the
           mean and sample SD over seeds.
  tasks    "E5-2-accuracy-by-task": accuracy at every task for all 9 pairs (all
           seen, base, incremental classes), with 9-line charts of the seed mean.
  figures  "E5-3-figures": shared-alpha bars, base/incremental bars and the 3x3
           grids of all 9 pairs, per seed and averaged.

Run scripts/report_e5.py first (it makes the figures).
Auth: WANDB_API_KEY from the environment or the ignored local .env file
(Kaggle: a Secret named WANDB_API_KEY). Use --mode offline to test without a key.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTITY = 'duongthienphu-university-of-science-vnuhcm'
PARTS = ('table', 'tasks', 'figures')
RUN_NAMES = {'table': 'E5-1-alpha-pairs-results', 'tasks': 'E5-2-accuracy-by-task',
             'figures': 'E5-3-figures'}
REFERENCE = (1.0, 1.0)  # the E1 classwise setting (E3 for training seeds 2 and 3)
# CIFAR-100 Table 4 values (Avg, Final) as logged by E2; the paper has no alpha=0.5
# and no mixed pairs.
PAPER_TABLE4 = {(0.0, 0.0): (62.8, 52.1), (1.0, 1.0): (70.9, 62.1)}
FIGURE_STEMS = {'e5_figure': 'seen_classes', 'e5_figure_groups': 'base_incremental',
                'e5_figure_pairs': 'all_9_pairs'}
TASK_METRICS = {'seen_acc_by_task': 'seen_accuracy', 'base_acc_by_task': 'base_accuracy',
                'incremental_acc_by_task': 'incremental_accuracy'}


def load_api_key():
    env_path = ROOT / '.env'
    if env_path.is_file():
        for line in env_path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition('=')
            if separator and key.strip() == 'WANDB_API_KEY':
                os.environ.setdefault('WANDB_API_KEY', value.strip().strip('"\''))
                break
    if not os.environ.get('WANDB_API_KEY'):
        raise RuntimeError('Set WANDB_API_KEY in the environment or the local ignored .env file')


def index_results(results):
    found = {(t['backbone_seed'], t['alpha_base'], t['alpha_inc']): t for t in results['test']}
    seeds = sorted({key[0] for key in found})
    pairs = sorted({key[1:] for key in found})
    if len(found) != len(results['test']) or len(found) != len(seeds) * 9:
        raise ValueError('Expected exactly 9 alpha pairs per seed')
    return found, seeds, pairs


def variant(pair):
    return f'fecam-abase{pair[0]:g}-ainc{pair[1]:g}'


def sample_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def table4_tables(results):
    found, seeds, pairs = index_results(results)
    rows = []
    for seed in seeds:
        for pair in pairs:
            run, ref = found[(seed, *pair)], found[(seed, *REFERENCE)]
            paper_avg, paper_final = PAPER_TABLE4.get(pair, (None, None))
            rows.append({
                # E2 table4 columns first, same names and meaning.
                'run': f'{variant(pair)}__seed{seed}', 'seed': seed, 'variant': variant(pair),
                'avg_acc_pct': run['avg_acc'], 'final_acc_pct': run['final_acc'],
                'paper_avg_acc_pct': paper_avg, 'paper_final_acc_pct': paper_final,
                'avg_delta_pp': None if paper_avg is None else run['avg_acc'] - paper_avg,
                'final_delta_pp': (None if paper_final is None
                                   else run['final_acc'] - paper_final),
                # E5 additions.
                'alpha_base': pair[0], 'alpha_inc': pair[1],
                'acc_base_pct': run['final_base_acc'],
                'acc_incremental_pct': run['final_incremental_acc'],
                'avg_delta_vs_alpha1_pp': run['avg_acc'] - ref['avg_acc'],
                'final_delta_vs_alpha1_pp': run['final_acc'] - ref['final_acc'],
            })
    metrics = ('avg_acc_pct', 'final_acc_pct', 'acc_base_pct', 'acc_incremental_pct',
               'avg_delta_vs_alpha1_pp', 'final_delta_vs_alpha1_pp')
    mean = []
    for pair in pairs:
        group = [row for row in rows if row['variant'] == variant(pair)]
        row = {'variant': variant(pair), 'alpha_base': pair[0], 'alpha_inc': pair[1],
               'n_seeds': len(group)}
        for name in metrics:
            values = [g[name] for g in group]
            row[name] = float(np.mean(values))
            row[f'{name}_std'] = sample_std(values)
        mean.append(row)
    return {'alpha_pairs': rows, 'alpha_pairs_mean': mean}


def task_tables(results):
    """One wide table per metric: a row per pair and seed, plus a seed-mean row."""
    found, seeds, pairs = index_results(results)
    n_tasks = len(results['tasks'])
    out = {}
    for name, key in TASK_METRICS.items():
        rows = []
        for pair in pairs:
            curves = [[s[key] for s in found[(seed, *pair)]['sessions']] for seed in seeds]
            # Task 0 has no incremental classes, so its value is None for every seed.
            mean = [None if column[0] is None else float(np.mean(column))
                    for column in zip(*curves)]
            for label, curve in [*zip(map(str, seeds), curves), ('mean', mean)]:
                rows.append({'variant': variant(pair), 'alpha_base': pair[0],
                             'alpha_inc': pair[1], 'seed': label,
                             **{f'T{t}': curve[t] for t in range(n_tasks)}})
        out[name] = rows
    return out


def line_charts(tables, n_tasks):
    """(key, title, x, 9 series, 9 names) of the seed-mean curves."""
    charts = []
    for name, rows in tables.items():
        first = 1 if name == 'incremental_acc_by_task' else 0
        means = [row for row in rows if row['seed'] == 'mean']
        charts.append((name.replace('_by_task', '_chart'),
                       f'{name.replace("_by_task", "")} (mean of seeds), %',
                       list(range(first, n_tasks)),
                       [[row[f'T{t}'] for t in range(first, n_tasks)] for row in means],
                       [row['variant'] for row in means]))
    return charts


def to_table(wandb, rows):
    return wandb.Table(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='outputs/e5/results.json')
    parser.add_argument('--report-dir', help='Directory from report_e5.py (default <results dir>/report)')
    parser.add_argument('--project', default='fecam-study')
    parser.add_argument('--entity', default=DEFAULT_ENTITY)
    parser.add_argument('--mode', default='online', choices=('online', 'offline'))
    parser.add_argument('--parts', nargs='+', choices=PARTS, default=list(PARTS),
                        help='Upload only some runs (e.g. to retry one)')
    args = parser.parse_args(argv)

    results_path = Path(args.results).resolve()
    results = json.loads(results_path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5 results are incomplete')
    report = Path(args.report_dir) if args.report_dir else results_path.parent / 'report'
    _, seeds, pairs = index_results(results)
    images = {f'{group}/{label}': report / f'{stem}{"" if label == "mean" else "_" + label}.png'
              for stem, group in FIGURE_STEMS.items()
              for label in [*(f'seed{seed}' for seed in seeds), 'mean']}
    missing = [str(path) for path in images.values() if not path.is_file()]
    if 'figures' in args.parts and missing:
        raise FileNotFoundError(f'Run scripts/report_e5.py first; missing {missing}')
    if args.mode == 'online':
        load_api_key()
    import wandb

    config = {
        'seeds': seeds, 'protocol': results['config']['protocol'],
        'variants': [variant(pair) for pair in pairs],
        'checkpoint_sha256': {str(b['backbone_seed']): b['checkpoint_sha256']
                              for b in results['backbones']},
        'class_order_sha256': results['class_order_sha256'],
        'git_commit': results['provenance']['git_commit'],
        'classifier': results['config']['classifier'],
    }
    notes = ('E5: FeCAM classwise with correlation-normalization level alpha, set separately '
             'for base (task 0) and incremental classes, evaluated on the CIFAR-100 test set. '
             'alpha=(1,1) is the E1 setting (E3 for seeds 2 and 3). Scoring uses L2 '
             'normalization like E1; E2 table4 runs use pseudo-inverse scoring, so do not '
             'compare E5 numbers with E2 numbers directly.')
    for part in [p for p in PARTS if p in args.parts]:
        run = wandb.init(project=args.project, entity=args.entity, mode=args.mode,
                         group='E5', job_type='summary', name=RUN_NAMES[part],
                         tags=['E5', 'alpha-pairs'], config=config, notes=notes,
                         reinit=True)
        try:
            artifact = wandb.Artifact(f'e5-{part}', type='evaluation')
            artifact.add_file(str(results_path))
            if part == 'table':
                payload = {k: to_table(wandb, v) for k, v in table4_tables(results).items()}
            elif part == 'tasks':
                tables = task_tables(results)
                payload = {k: to_table(wandb, v) for k, v in tables.items()}
                for key, title, xs, ys, names in line_charts(tables, len(results['tasks'])):
                    payload[key] = wandb.plot.line_series(xs=xs, ys=ys, keys=names,
                                                          title=title, xname='session')
            else:
                payload = {key: wandb.Image(str(path)) for key, path in images.items()}
                for path in images.values():
                    artifact.add_file(str(path))
            run.log(payload)
            run.log_artifact(artifact)
        finally:
            run.finish()
    print('Uploaded E5 to W&B.')


if __name__ == '__main__':
    main()
