"""Upload E5 to W&B, presented like E1/E3: one run per method plus comparison runs.

Parts (--parts, default all):
  runs    9 runs, one per (shared alpha, backbone seed), with the same metric names
          as the E1/E3 runs so their W&B charts can be overlaid.
  shared  "E5-1-alpha-shared-comparison-csv": main result, seen-class accuracy by
          task, one wide table per seed, seed stability (mean ± sample SD), figures.
  groups  "E5-2-base-incremental-comparison-csv": Acc_base / Acc_incremental /
          seen accuracy by task and at the last task, figures.
  pairs   "E5-3-alpha-pairs-comparison-csv": supplementary, all 9
          (alpha_base, alpha_inc) pairs per seed and mean ± sample SD.

Run scripts/report_e5.py first (it makes the wide tables and figures).
Auth: WANDB_API_KEY from the environment or the ignored local .env file
(Kaggle: a Secret named WANDB_API_KEY). Use --mode offline to test without a key.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import CLMetrics

DEFAULT_ENTITY = 'duongthienphu-university-of-science-vnuhcm'
PARTS = ('runs', 'shared', 'groups', 'pairs')
SHARED_ALPHAS = (0.0, 0.5, 1.0)
REFERENCE = 1.0  # alpha=1 is the E1 classwise setting (E3 for seeds 2 and 3)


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


def method_name(alpha):
    suffix = ' (E1/E3)' if alpha == REFERENCE else ''
    return f'FeCAM classwise α={alpha:g}{suffix}'


def index_results(results):
    found = {(t['backbone_seed'], t['alpha_base'], t['alpha_inc']): t for t in results['test']}
    return found, sorted({key[0] for key in found})


def bwt(result, tasks):
    metrics = CLMetrics(len(tasks), task_sizes=[len(task) for task in tasks])
    for session in result['sessions']:
        metrics.update(session['task'], session['task_accuracies'])
    return float(metrics.compute()['bwt'])


def with_std(seed_rows, values):
    """Per-seed rows followed by one mean±sample_std row (the E3 table layout).

    values: column names to aggregate; each gets a "<name>_std" column.
    """
    out = [dict(row, **{f'{name}_std': None for name in values}) for row in seed_rows]
    mean = dict(seed_rows[0], row_type='mean±sample_std',
                seed=f'{seed_rows[0]["seed"]}–{seed_rows[-1]["seed"]}')
    if 'checkpoint_sha256' in mean:
        mean['checkpoint_sha256'] = None
    for name in values:
        column = [row[name] for row in seed_rows]
        mean[name] = float(np.mean(column))
        mean[f'{name}_std'] = float(np.std(column, ddof=1)) if len(column) > 1 else None
    return out + [mean]


def shared_tables(results):
    found, seeds = index_results(results)
    shas = {b['backbone_seed']: b['checkpoint_sha256'] for b in results['backbones']}
    by_task, stability = [], []
    for alpha in SHARED_ALPHAS:
        rows = []
        for seed in seeds:
            run, ref = found[(seed, alpha, alpha)], found[(seed, REFERENCE, REFERENCE)]
            for session, ref_session in zip(run['sessions'], ref['sessions']):
                by_task.append({
                    'method': method_name(alpha), 'classifier': 'fecam',
                    'covariance_mode': 'classwise', 'alpha': alpha, 'seed': seed,
                    'task': session['task'], 'classes_seen': session['classes_seen'],
                    'seen_acc_percent': session['seen_accuracy'],
                    'delta_vs_alpha1_pp': session['seen_accuracy'] - ref_session['seen_accuracy'],
                })
            rows.append({
                'row_type': 'seed', 'seed': str(seed), 'method': method_name(alpha),
                'alpha': alpha, 'checkpoint_sha256': shas[seed],
                'avg_acc_percent': run['avg_acc'], 'final_acc_percent': run['final_acc'],
                'avg_delta_vs_alpha1_pp': run['avg_acc'] - ref['avg_acc'],
                'final_delta_vs_alpha1_pp': run['final_acc'] - ref['final_acc'],
            })
        stability += with_std(rows, ('avg_acc_percent', 'final_acc_percent',
                                     'avg_delta_vs_alpha1_pp', 'final_delta_vs_alpha1_pp'))
    return {'E5/seed_stability': stability, 'E5/seen_accuracy_by_task': by_task}


def group_tables(results):
    found, seeds = index_results(results)
    by_task, final = [], []
    for alpha in SHARED_ALPHAS:
        rows = []
        for seed in seeds:
            run = found[(seed, alpha, alpha)]
            for session in run['sessions']:
                by_task.append({
                    'method': method_name(alpha), 'alpha': alpha, 'seed': seed,
                    'task': session['task'], 'classes_seen': session['classes_seen'],
                    'acc_base_percent': session['base_accuracy'],
                    'acc_incremental_percent': session['incremental_accuracy'],
                    'seen_acc_percent': session['seen_accuracy'],
                })
            rows.append({'row_type': 'seed', 'seed': str(seed), 'method': method_name(alpha),
                         'alpha': alpha, 'acc_base_percent': run['final_base_acc'],
                         'acc_incremental_percent': run['final_incremental_acc'],
                         'final_acc_percent': run['final_acc']})
        final += with_std(rows, ('acc_base_percent', 'acc_incremental_percent',
                                 'final_acc_percent'))
    return {'E5/base_incremental_final': final, 'E5/base_incremental_by_task': by_task}


def pair_tables(results):
    found, seeds = index_results(results)
    table = []
    for alpha_base, alpha_inc in sorted({(a, b) for _, a, b in found}):
        rows = []
        for seed in seeds:
            run = found[(seed, alpha_base, alpha_inc)]
            rows.append({'row_type': 'seed', 'seed': str(seed), 'alpha_base': alpha_base,
                         'alpha_inc': alpha_inc, 'shared_alpha': alpha_base == alpha_inc,
                         'avg_acc_percent': run['avg_acc'], 'final_acc_percent': run['final_acc'],
                         'acc_base_percent': run['final_base_acc'],
                         'acc_incremental_percent': run['final_incremental_acc']})
        table += with_std(rows, ('avg_acc_percent', 'final_acc_percent', 'acc_base_percent',
                                 'acc_incremental_percent'))
    return {'E5/alpha_pairs': table}


def run_payload(results, seed, alpha):
    """History rows and summary of one E1-style run (shared alpha, one seed)."""
    found, _ = index_results(results)
    run, ref = found[(seed, alpha, alpha)], found[(seed, REFERENCE, REFERENCE)]
    history = []
    for session in run['sessions']:
        row = {'task': session['task'], 'classes_seen': session['classes_seen'],
               'seen_acc_percent': session['seen_accuracy'],
               'plasticity_percent': session['task_accuracies'][-1],
               'base_acc_percent': session['base_accuracy'],
               **{f'task_{i}_acc_percent': value
                  for i, value in enumerate(session['task_accuracies'])}}
        if session['incremental_accuracy'] is not None:
            row['incremental_acc_percent'] = session['incremental_accuracy']
        history.append(row)
    backbone = next(b for b in results['backbones'] if b['backbone_seed'] == seed)
    summary = {
        'avg_acc_percent': run['avg_acc'], 'final_acc_percent': run['final_acc'],
        'bwt_percent': bwt(run, results['tasks']),
        'avg_delta_vs_alpha1_pp': run['avg_acc'] - ref['avg_acc'],
        'final_delta_vs_alpha1_pp': run['final_acc'] - ref['final_acc'],
        'checkpoint_sha256': backbone['checkpoint_sha256'],
        'class_order_sha256': results['class_order_sha256'],
        'group_weight_decay': results['config']['training']['weight_decay'],
        'paper_weight_decay': 0.0001,
    }
    return history, summary


def to_table(wandb, rows):
    return wandb.Table(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def read_csv(path):
    """Read a wide report table, restoring numbers so W&B can sort and plot them."""
    def value(name, text):
        if name == 'task':
            return text
        return None if text == '' else float(text)
    with Path(path).open(encoding='utf-8') as handle:
        return [{name: value(name, text) for name, text in row.items()}
                for row in csv.DictReader(handle)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='outputs/e5/results.json')
    parser.add_argument('--report-dir', help='Directory from report_e5.py (default <results dir>/report)')
    parser.add_argument('--project', default='fecam-study')
    parser.add_argument('--entity', default=DEFAULT_ENTITY)
    parser.add_argument('--mode', default='online', choices=('online', 'offline'))
    parser.add_argument('--parts', nargs='+', choices=PARTS, default=list(PARTS),
                        help='Upload only some parts (e.g. to retry one)')
    args = parser.parse_args(argv)

    results_path = Path(args.results).resolve()
    results = json.loads(results_path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5 results are incomplete')
    report = Path(args.report_dir) if args.report_dir else results_path.parent / 'report'
    _, seeds = index_results(results)
    labels = [*(f'seed{seed}' for seed in seeds), 'mean']
    figures = {stem: [report / f'{stem}{"" if s == "mean" else "_" + s}.png' for s in labels]
               for stem in ('e5_figure', 'e5_figure_groups')}
    needed = [*figures['e5_figure'], *figures['e5_figure_groups'],
              *(report / f'e5_table_{s}.csv' for s in labels)]
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Run scripts/report_e5.py first; missing {missing}')
    if args.mode == 'online':
        load_api_key()
    import wandb

    common = dict(project=args.project, entity=args.entity, mode=args.mode, reinit=True)
    protocol = results['config']['protocol']

    if 'runs' in args.parts:
        for seed in seeds:
            for alpha in SHARED_ALPHAS:
                history, summary = run_payload(results, seed, alpha)
                config = {key: value for key, value in results['config'].items() if key != 'e5'}
                config['seed'] = seed
                config['classifier'] = dict(config['classifier'], corr_norm_alpha=alpha,
                                            correlation_normalization=alpha > 0)
                run = wandb.init(
                    **common, group=f'e5-seed-{seed}', job_type='e5-alpha',
                    name=f'e5-fecam-classwise-alpha-{alpha:g}-seed-{seed}',
                    tags=['e5-alpha', 'fecam', 'classwise', f'alpha-{alpha:g}', f'seed-{seed}',
                          protocol],
                    config=config,
                    notes=('E5: FeCAM classwise with one correlation-normalization level alpha '
                           'for all classes. Runs of one seed share the checkpoint and class '
                           'order; alpha=1 is the E1 setting (E3 for seeds 2 and 3).'),
                )
                try:
                    for row in history:
                        run.log(row, step=row['task'])
                    run.summary.update(summary)
                finally:
                    run.finish()

    comparisons = {
        'shared': ('E5-1-alpha-shared-comparison-csv', shared_tables, figures['e5_figure'],
                   'E5/seen_accuracy_figure'),
        'groups': ('E5-2-base-incremental-comparison-csv', group_tables,
                   figures['e5_figure_groups'], 'E5/base_incremental_figure'),
        'pairs': ('E5-3-alpha-pairs-comparison-csv', pair_tables, [], None),
    }
    for part, (name, build, images, image_key) in comparisons.items():
        if part not in args.parts:
            continue
        run = wandb.init(
            **common, group='e5-split-covariance-norm', job_type='comparison-csv', name=name,
            tags=['CIFAR-100', 'E5', 'alpha', f'seeds-{seeds[0]}-{seeds[-1]}'],
            config={'seeds': seeds, 'protocol': protocol,
                    'methods': [method_name(a) for a in SHARED_ALPHAS]},
        )
        try:
            tables = build(results)
            if part == 'shared':
                for label in labels:
                    tables[f'E5/table_{label}'] = read_csv(report / f'e5_table_{label}.csv')
            payload = {key: to_table(wandb, rows) for key, rows in tables.items()}
            for label, path in zip(labels, images):
                payload[f'{image_key}_{label}'] = wandb.Image(str(path))
            run.log(payload)
            artifact = wandb.Artifact(f'e5-{part}-results', type='evaluation-results')
            artifact.add_file(str(results_path))
            for path in images:
                artifact.add_file(str(path))
            run.log_artifact(artifact)
        finally:
            run.finish()
    print('Uploaded E5 to W&B.')


if __name__ == '__main__':
    main()
