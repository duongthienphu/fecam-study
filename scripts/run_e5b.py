"""E5b: FeCAM with a backbone trained on 20 base classes vs the E5 backbones (50 classes).

Same incremental tasks (E5 tasks 1-5), same classifier settings, shared alpha in {0, 0.5, 1}.
B20 drops the 30 E5 base classes that follow the first 20 of the 1993 order, so the
B20 run has 70 classes. Three runs per seed and alpha:
  B50      E5 backbone, E5 protocol (100 classes)
  B50@70   E5 backbone evaluated on the B20 protocol's 70 classes (the fair control:
           same classes and classifier as B20, only the backbone differs)
  B20      backbone trained on 20 base classes, 70 classes
Writes <output-dir>/results.json; then run scripts/report_e5b.py.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_e5 import extract_all
from run_experiment import ROOT, load_config, provenance, validate_checkpoint, write_json
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5b import evaluate
from src.engine.train_base import load_checkpoint

CONFIGS = {'B20': 'configs/experiments/e5b_base20.yaml',
           'B50': 'configs/experiments/e5_split_covariance_norm.yaml'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b20-checkpoints', nargs='+', required=True)
    parser.add_argument('--b50-checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5b-base20')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out = out if out.is_absolute() else ROOT / out
    if (out / 'results.json').exists():
        raise FileExistsError(f'{out / "results.json"} exists; use a new --output-dir')
    configs = {name: load_config(ROOT / path) for name, path in CONFIGS.items()}
    splits = {name: TaskSplit(**config['split']) for name, config in configs.items()}
    # Original class ids of every task; the incremental tasks must be identical.
    tasks = {name: [[split.class_order[i] for i in task] for task in split.tasks]
             for name, split in splits.items()}
    if tasks['B20'][1:] != tasks['B50'][1:] or tasks['B20'][0] != tasks['B50'][0][:20]:
        raise ValueError('B20 must keep the first 20 E5 base classes and all E5 incremental tasks')
    shared_base = tasks['B20'][0]
    alphas = [float(a) for a in configs['B20']['e5b']['alphas']]
    if configs['B20']['classifier'] != configs['B50']['classifier']:
        raise ValueError('B20 and B50 must use the same classifier settings')

    data_root = Path(configs['B20']['dataset']['root'])
    data = load_cifar100(data_root if data_root.is_absolute() else ROOT / data_root)
    report = {'experiment': 'e5b-base20', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'alphas': alphas, 'tasks': tasks, 'shared_base': shared_base,
              'class_names': data['test'].features['fine_label'].names,
              'classifier': configs['B20']['classifier'], 'provenance': provenance(),
              'backbones': [], 'runs': []}
    for name, checkpoints in (('B20', args.b20_checkpoints), ('B50', args.b50_checkpoints)):
        split, order = splits[name], np.array(splits[name].class_order)
        for checkpoint in checkpoints:
            checkpoint = Path(checkpoint).resolve()
            _, metadata = load_checkpoint(checkpoint, 'cpu')
            seed = metadata['config']['seed']
            config = dict(configs[name], seed=seed)
            validate_checkpoint(metadata, config, split)
            if any(b['backbone'] == name and b['seed'] == seed for b in report['backbones']):
                raise ValueError(f'Two {name} checkpoints have training seed {seed}')
            feats = extract_all(data, split, config, checkpoint, args.device,
                                out / 'features' / f'{name}-seed{seed}.pt')
            report['backbones'].append({'backbone': name, 'seed': seed,
                                        'checkpoint': str(checkpoint),
                                        'checkpoint_sha256': feats['checkpoint_sha256']})
            x, y, _ = feats['train']
            tx, ty, _ = feats['test']
            y, ty = order[y.numpy()], order[ty.numpy()]  # split positions -> original ids
            protocols = [(name, tasks[name])] + ([('B50@70', tasks['B20'])] if name == 'B50' else [])
            for run_name, run_tasks in protocols:
                for alpha in alphas:
                    sessions = evaluate(configs[name]['classifier'], run_tasks, shared_base,
                                        x, y, tx, ty, alpha)
                    report['runs'].append({'backbone': run_name, 'seed': seed, 'alpha': alpha,
                                           'sessions': sessions})
                    last = sessions[-1]
                    print(f'{run_name} seed{seed} alpha={alpha}: T5 seen={last["acc_seen"]:.2f} '
                          f'shared base={last["acc_shared_base"]:.2f} inc={last["acc_inc"]:.2f} '
                          f'within inc={last["within_inc"]:.2f}', flush=True)
    seeds = {name: sorted(b['seed'] for b in report['backbones'] if b['backbone'] == name)
             for name in CONFIGS}
    if seeds['B20'] != seeds['B50']:
        print(f'WARNING: B20 seeds {seeds["B20"]} != B50 seeds {seeds["B50"]}', flush=True)
    report.update(finished_utc=datetime.now(timezone.utc).isoformat(), status='completed')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'results.json', report)
    print(f'Completed E5b: {out / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
