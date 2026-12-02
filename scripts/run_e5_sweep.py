"""E5-eigen step 3: sweep the diagonal-normalization level alpha and the shrinkage gamma.

FeCAM applies Eq. (8) shrinkage (gamma1 = gamma2 = gamma) and then Eq. (7), the
diagonal normalization D^(-alpha/2) S D^(-alpha/2). E1 is alpha = 1, gamma = 1.
Earlier steps kept both fixed and limited alpha to [0, 1]. Here:
  diag    alpha in ALPHAS (including alpha > 1) x gamma in GAMMAS
  volume  gamma in GAMMAS (volume normalization has no alpha)
Same checkpoints, Tukey and L2 as E5; evaluated on the CIFAR-100 test set at
every task. Compared directly on test, so results are descriptive.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from run_e5 import extract_all
from run_experiment import ROOT, load_config, provenance, validate_checkpoint, write_json
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5_eigen import run_variant
from src.engine.train_base import load_checkpoint

ALPHAS = (0.75, 1.0, 1.25, 1.5, 2.0)
GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def run_name(variant, alpha, gamma):
    return f'{variant}__a{"-" if alpha is None else format(alpha, "g")}_g{gamma:g}'


def grid():
    """(variant, method, alpha, gamma) for every run of one seed."""
    for gamma in GAMMAS:
        for alpha in ALPHAS:
            yield 'diag', 'diag', alpha, gamma
        yield 'volume', 'volume', None, gamma


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5_sweep')
    parser.add_argument('--features-dir')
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
    report = {'experiment': 'e5-eigen-sweep', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'config': base_config, 'tasks': split.tasks, 'alphas': list(ALPHAS),
              'gammas': list(GAMMAS), 'provenance': provenance(), 'backbones': []}
    tests = []
    for checkpoint in args.checkpoints:
        checkpoint = Path(checkpoint).resolve()
        _, metadata = load_checkpoint(checkpoint, 'cpu')
        seed = metadata['config']['seed']
        config = dict(base_config, seed=seed)
        validate_checkpoint(metadata, config, split)
        feats = extract_all(data, split, config, checkpoint, args.device,
                            features_dir / f'seed{seed}.pt')
        x, y, _ = feats['train']
        tx, ty, _ = feats['test']
        for variant, method, alpha, gamma in grid():
            cfg = dict(base_config['classifier'], shrinkage_gamma1=gamma, shrinkage_gamma2=gamma)
            start = perf_counter()
            result = run_variant(cfg, split.tasks, x, y, tx, ty, variant, method, alpha)
            result.update(backbone_seed=seed, alpha=alpha, gamma=gamma,
                          run=run_name(variant, alpha, gamma))
            tests.append(result)
            print(f'[test] seed{seed} {result["run"]:20s} avg={result["avg_acc"]:.2f} '
                  f'final={result["final_acc"]:.2f} base={result["final_base_acc"]:.2f} '
                  f'inc={result["final_incremental_acc"]:.2f} ({perf_counter() - start:.0f}s)',
                  flush=True)
        report['backbones'].append({'backbone_seed': seed, 'checkpoint': str(checkpoint),
                                    'checkpoint_sha256': feats['checkpoint_sha256']})
    report.update(test=tests, finished_utc=datetime.now(timezone.utc).isoformat(),
                  status='completed')
    write_json(output / 'results.json', report)
    print(f'Completed E5-sweep: {output / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
