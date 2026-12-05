"""Upload the backbone-dependence comparison (poster weakness 1) to W&B.

Reads the E5b results.json and keeps only the standard FeCAM classwise setting
(the E1 classifier). Backbones, all with the same classifier and incremental tasks:
  B50      backbone trained on 50 base classes, standard protocol (100 classes)
  B50@70   the same B50 backbone evaluated on the B20 protocol's 70 classes
  B20      backbone trained on 20 base classes, 70 classes (20 base + the 5 B50 tasks)
B20 vs B50@70 is the fair comparison: same classes and classifier, only the backbone
differs.

Runs (group "P1-backbone-dependence", tags poster + backbone-dependence):
  one run per backbone and seed, e.g. "P1-B20-seed1": metrics logged per task
    (step = task), so W&B can overlay curves and average them by backbone;
  "P1-summary": tables (per seed, mean +- SD, by task) and mean-curve charts.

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
GROUP = 'P1-backbone-dependence'
TAGS = ['poster', 'backbone-dependence']
STANDARD_ALPHA = 1.0  # the standard FeCAM classwise setting (E1)
BACKBONES = ('B50', 'B50@70', 'B20')
FAIR = ('B20', 'B50@70')
DESCRIPTION = {
    'B50': 'backbone trained on 50 base classes; 100 classes (50 base + 5x10)',
    'B50@70': 'B50 backbone evaluated on the 70 classes of the B20 protocol',
    'B20': 'backbone trained on 20 base classes; 70 classes (20 base + 5x10)',
}
# W&B metric name -> key in each session of results.json
METRICS = {
    'acc_all': 'acc_seen',               # all seen classes
    'acc_base': 'acc_base',              # base classes of this protocol (50 for B50, else 20)
    'acc_base20': 'acc_shared_base',     # the 20 base classes every backbone shares
    'acc_incremental': 'acc_inc',        # classes added after task 0
    'within_incremental': 'within_inc',  # argmin over incremental classes only
    'base_to_inc': 'base_to_inc',        # % of base images predicted as an incremental class
    'inc_to_base': 'inc_to_base',        # % of incremental images predicted as a base class
}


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


def standard_runs(results):
    """{(backbone, seed): sessions} for the standard setting only."""
    runs = {(r['backbone'], r['seed']): r['sessions'] for r in results['runs']
            if r['alpha'] == STANDARD_ALPHA}
    seeds = sorted({seed for _, seed in runs})
    missing = [(b, s) for b in BACKBONES for s in seeds if (b, s) not in runs]
    if missing:
        raise ValueError(f'Missing runs in results.json: {missing}')
    return runs, seeds


def summary_row(sessions):
    """Final and average (over tasks) accuracy of one run."""
    last = sessions[-1]
    return {'final_acc': last['acc_seen'],
            'avg_acc': float(np.mean([s['acc_seen'] for s in sessions])),
            'final_base_acc': last['acc_base'], 'final_base20_acc': last['acc_shared_base'],
            'final_incremental_acc': last['acc_inc'],
            'final_within_incremental': last['within_inc']}


def sample_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def tables(runs, seeds):
    per_seed = [{'backbone': b, 'seed': s, **summary_row(runs[(b, s)])}
                for b in BACKBONES for s in seeds]
    # The fair gap per seed, then summarized like the backbones.
    for s in seeds:
        rows = {r['backbone']: r for r in per_seed if r['seed'] == s}
        per_seed.append({'backbone': 'B20 - B50@70', 'seed': s,
                         **{k: rows[FAIR[0]][k] - rows[FAIR[1]][k]
                            for k in rows[FAIR[0]] if k not in ('backbone', 'seed')}})
    names = [k for k in per_seed[0] if k not in ('backbone', 'seed')]
    mean = []
    for label in (*BACKBONES, 'B20 - B50@70'):
        group = [r for r in per_seed if r['backbone'] == label]
        row = {'backbone': label, 'n_seeds': len(group)}
        for name in names:
            values = [g[name] for g in group]
            row[name] = float(np.mean(values))
            row[f'{name}_std'] = sample_std(values)
        mean.append(row)

    n_tasks = len(runs[(BACKBONES[0], seeds[0])])
    by_task = []
    for metric, key in METRICS.items():
        curves = {b: [[sess[key] for sess in runs[(b, s)]] for s in seeds] for b in BACKBONES}
        curves['B20 - B50@70'] = [[None if a is None else a - c for a, c in zip(x, y)]
                                  for x, y in zip(curves[FAIR[0]], curves[FAIR[1]])]
        for label, per in curves.items():
            for seed, curve in [*zip(map(str, seeds), per), ('mean', None)]:
                if curve is None:
                    curve = [None if col[0] is None else float(np.mean(col)) for col in zip(*per)]
                by_task.append({'metric': metric, 'backbone': label, 'seed': seed,
                                **{f'T{t}': curve[t] for t in range(n_tasks)}})
    return {'final_avg_per_seed': per_seed, 'final_avg_mean': mean, 'accuracy_by_task': by_task}


def to_table(wandb, rows):
    return wandb.Table(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='E5b results.json')
    parser.add_argument('--project', default='fecam-study')
    parser.add_argument('--entity', default=DEFAULT_ENTITY)
    parser.add_argument('--mode', default='online', choices=('online', 'offline'))
    parser.add_argument('--skip-per-seed', action='store_true',
                        help='Upload only the summary run (e.g. to retry it)')
    args = parser.parse_args(argv)

    results_path = Path(args.results).resolve()
    results = json.loads(results_path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('results.json is incomplete')
    runs, seeds = standard_runs(results)
    sha = {(b['backbone'], b['seed']): b['checkpoint_sha256'] for b in results['backbones']}
    if args.mode == 'online':
        load_api_key()
    import wandb

    base = {'classifier': results['classifier'], 'class_order_seed': 1993,
            'incremental_tasks': results['tasks']['B20'][1:],
            'base20_classes': results['shared_base'],
            'git_commit': results['provenance']['git_commit']}
    notes = ('Poster weakness 1: FeCAM depends on the frozen backbone. Same classifier '
             '(FeCAM classwise, as E1) and same 5 incremental tasks; only the classes used to '
             'train the backbone differ. Fair comparison: B20 vs B50@70 (same 70 classes). '
             'Evaluated on the CIFAR-100 test set.')

    if not args.skip_per_seed:
        for backbone in BACKBONES:
            for seed in seeds:
                trained_on = 'B20' if backbone == 'B20' else 'B50'
                sessions = runs[(backbone, seed)]
                run = wandb.init(project=args.project, entity=args.entity, mode=args.mode,
                                 group=GROUP, job_type='eval', reinit=True,
                                 name=f'P1-{backbone}-seed{seed}', tags=TAGS + [backbone],
                                 notes=notes,
                                 config={**base, 'backbone': backbone, 'seed': seed,
                                         'base_classes': 20 if trained_on == 'B20' else 50,
                                         'total_classes': 100 if backbone == 'B50' else 70,
                                         'description': DESCRIPTION[backbone],
                                         'checkpoint_sha256': sha[(trained_on, seed)]})
                try:
                    for sess in sessions:
                        run.log({'task': sess['task'], 'classes_seen': sess['classes_seen'],
                                 **{name: sess[key] for name, key in METRICS.items()
                                    if sess[key] is not None}}, step=sess['task'])
                    run.summary.update(summary_row(sessions))
                finally:
                    run.finish()

    data = tables(runs, seeds)
    run = wandb.init(project=args.project, entity=args.entity, mode=args.mode, group=GROUP,
                     job_type='summary', name='P1-summary', tags=TAGS, notes=notes,
                     config={**base, 'seeds': seeds, 'backbones': DESCRIPTION}, reinit=True)
    try:
        payload = {k: to_table(wandb, v) for k, v in data.items()}
        means = [r for r in data['accuracy_by_task'] if r['seed'] == 'mean']
        n_tasks = len(runs[(BACKBONES[0], seeds[0])])
        for metric in ('acc_all', 'acc_base20', 'acc_incremental', 'within_incremental'):
            first = 0 if metric in ('acc_all', 'acc_base20') else 1
            rows = [r for r in means if r['metric'] == metric and r['backbone'] in BACKBONES]
            payload[f'chart_{metric}'] = wandb.plot.line_series(
                xs=list(range(first, n_tasks)),
                ys=[[r[f'T{t}'] for t in range(first, n_tasks)] for r in rows],
                keys=[r['backbone'] for r in rows],
                title=f'{metric} by task (mean of {len(seeds)} seeds), %', xname='task')
        run.log(payload)
        # Attach only the standard-setting runs, not the whole E5b file.
        artifact = wandb.Artifact('backbone-dependence-results', type='evaluation')
        with artifact.new_file('backbone_dependence_results.json', encoding='utf-8') as f:
            json.dump({**{k: v for k, v in results.items() if k not in ('runs', 'alphas')},
                       'runs': [{'backbone': b, 'seed': s, 'sessions': runs[(b, s)]}
                                for b in BACKBONES for s in seeds]}, f, indent=1)
        run.log_artifact(artifact)
    finally:
        run.finish()
    print('Uploaded the backbone-dependence comparison to W&B.')


if __name__ == '__main__':
    main()
