"""Upload E5 results to Weights & Biases.

Creates, in one W&B group (default "e5-split-covariance-norm"):
  * one run per test configuration actually selected (best shared level, best
    pair), logging Acc_base / Acc_incremental / Acc_seen at every task;
  * one "e5-summary" run with the validation, test and per-class tables, the
    figure, and an artifact holding results.json, selection.json and the CSVs.

Auth: WANDB_API_KEY from the environment or the ignored local .env file
(Kaggle: a Secret named WANDB_API_KEY). Use --mode offline to test without a key.
"""

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTITY = 'duongthienphu-university-of-science-vnuhcm'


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


def read_csv(path):
    with Path(path).open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def to_table(wandb, rows):
    return wandb.Table(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='outputs/e5/results.json')
    parser.add_argument('--report-dir', help='Directory from report_e5.py (default <results dir>/report)')
    parser.add_argument('--project', default='fecam-study')
    parser.add_argument('--entity', default=DEFAULT_ENTITY)
    parser.add_argument('--group', default='e5-split-covariance-norm')
    parser.add_argument('--mode', default='online', choices=('online', 'offline'))
    args = parser.parse_args(argv)

    results_path = Path(args.results).resolve()
    results = json.loads(results_path.read_text(encoding='utf-8'))
    if results.get('status') != 'completed':
        raise ValueError('E5 results are incomplete')
    report_dir = Path(args.report_dir) if args.report_dir else results_path.parent / 'report'
    files = {name: report_dir / name for name in
             ('e5_validation.csv', 'e5_test.csv', 'e5_test_per_class.csv', 'e5_figure.png')}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Run scripts/report_e5.py first; missing {missing}')
    if args.mode == 'online':
        load_api_key()
    import wandb

    common = dict(project=args.project, entity=args.entity, group=args.group, mode=args.mode)
    backbones = {b['backbone_seed']: b for b in results['backbones']}
    roles = {}
    for s in results['selection']:
        for role in ('shared', 'pair'):
            roles.setdefault((s['backbone_seed'], *s[role]), set()).add(
                f'best_{role}@split{s["split_seed"]}')

    for test in results['test']:
        key = (test['backbone_seed'], test['alpha_base'], test['alpha_inc'])
        seed, alpha_base, alpha_inc = key
        run = wandb.init(
            **common, job_type='e5-test',
            name=f'e5-test-seed{seed}-abase{alpha_base}-ainc{alpha_inc}',
            tags=['e5', 'test', f'seed-{seed}', *sorted(roles[key])],
            config={**results['config'], 'backbone_seed': seed, 'alpha_base': alpha_base,
                    'alpha_inc': alpha_inc, 'selected_as': sorted(roles[key]),
                    'checkpoint_sha256': backbones[seed]['checkpoint_sha256']},
            reinit=True,
        )
        try:
            for session in test['sessions']:
                run.log({'task': session['task'], 'classes_seen': session['classes_seen'],
                         'acc_base': session['base_accuracy'],
                         'acc_incremental': session['incremental_accuracy'],
                         'acc_seen': session['seen_accuracy']}, step=session['task'])
            run.summary.update({'final_acc': test['final_acc'],
                                'final_base_acc': test['final_base_acc'],
                                'final_incremental_acc': test['final_incremental_acc'],
                                'avg_acc': test['avg_acc']})
        finally:
            run.finish()

    run = wandb.init(**common, job_type='e5-summary', name='e5-summary',
                     tags=['e5', 'summary'], config=results['config'], reinit=True)
    try:
        run.log({
            'validation_table': to_table(wandb, read_csv(files['e5_validation.csv'])),
            'test_table': to_table(wandb, read_csv(files['e5_test.csv'])),
            'test_per_class_table': to_table(wandb, read_csv(files['e5_test_per_class.csv'])),
            'figure': wandb.Image(str(files['e5_figure.png'])),
        })
        run.summary.update({'selection': results['selection'],
                            'regression_check': [b['regression_check'] for b in results['backbones']]})
        artifact = wandb.Artifact('e5-split-covariance-norm', type='results')
        artifact.add_file(str(results_path))
        selection = results_path.parent / 'selection.json'
        if selection.is_file():
            artifact.add_file(str(selection))
        for path in files.values():
            artifact.add_file(str(path))
        run.log_artifact(artifact)
    finally:
        run.finish()
    print('Uploaded E5 to W&B.')


if __name__ == '__main__':
    main()
