"""E5-eigen: eigenvalue-based covariance normalization vs Eq. (7), test set.

Per backbone checkpoint (training seeds 1, 2, 3): extract frozen features once,
then fit every variant of src/engine/e5_eigen.py on all train features and
evaluate on the CIFAR-100 test set at every task. Same checkpoint, shrinkage,
Tukey and L2 settings as E5; `diag_a1_E1` is the E1/E3 classwise setting.
Variants are compared directly on test, so results are descriptive.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from run_e5 import extract_all
from run_experiment import (ROOT, load_config, provenance, validate_checkpoint, write_json)
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5_eigen import VARIANTS, run_variant
from src.engine.train_base import load_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5_eigen')
    parser.add_argument('--features-dir', help='Feature cache (default <output-dir>/features); '
                        'the E5 cache can be reused')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    base_config = load_config(ROOT / args.config)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'results.json').exists():
        raise FileExistsError(f'{output / "results.json"} exists; use a new --output-dir')
    features_dir = Path(args.features_dir) if args.features_dir else output / 'features'
    split = TaskSplit(**base_config['split'])
    data_root = Path(base_config['dataset']['root'])
    data = load_cifar100(data_root if data_root.is_absolute() else ROOT / data_root)
    report = {
        'experiment': 'e5-eigen-normalization', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'config': base_config, 'class_order': split.class_order, 'tasks': split.tasks,
        'class_order_sha256': hashlib.sha256(
            json.dumps(split.class_order, separators=(',', ':')).encode()).hexdigest(),
        'variants': [{'variant': n, 'method': m, 'param': p} for n, m, p in VARIANTS],
        'provenance': provenance(), 'backbones': [],
    }
    tests = []
    for checkpoint in args.checkpoints:
        checkpoint = Path(checkpoint).resolve()
        _, metadata = load_checkpoint(checkpoint, 'cpu')
        seed = metadata['config']['seed']
        if any(b['backbone_seed'] == seed for b in report['backbones']):
            raise ValueError(f'Two checkpoints have training seed {seed}')
        config = dict(base_config, seed=seed)
        validate_checkpoint(metadata, config, split)
        feats = extract_all(data, split, config, checkpoint, args.device,
                            features_dir / f'seed{seed}.pt')
        x, y, _ = feats['train']
        tx, ty, _ = feats['test']
        for name, method, param in VARIANTS:
            start = perf_counter()
            result = run_variant(base_config['classifier'], split.tasks, x, y, tx, ty,
                                 name, method, param)
            result['backbone_seed'] = seed
            tests.append(result)
            print(f'[test] seed{seed} {name:13s} avg={result["avg_acc"]:.2f} '
                  f'final={result["final_acc"]:.2f} base={result["final_base_acc"]:.2f} '
                  f'inc={result["final_incremental_acc"]:.2f} ({perf_counter() - start:.0f}s)',
                  flush=True)
        report['backbones'].append({'backbone_seed': seed, 'checkpoint': str(checkpoint),
                                    'checkpoint_sha256': feats['checkpoint_sha256']})
    report.update(test=tests, finished_utc=datetime.now(timezone.utc).isoformat(),
                  status='completed')
    write_json(output / 'results.json', report)
    print(f'Completed E5-eigen: {output / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
