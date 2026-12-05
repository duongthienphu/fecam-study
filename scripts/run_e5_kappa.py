"""E5-eigen step 2: base-class distance rescaling (kappa) on the CIFAR-100 test set.

Per backbone checkpoint: extract frozen features once, measure the natural kappa
(median base-class test d^2 / held-out train d^2, from step 1) and evaluate a
grid of kappa for the E1 setting and `volume` at every task. Each seed also gets
a run at its own measured kappa (`kappa_natural`). Kappa is compared directly on
test, so choose it on one seed and report the others (see report_e5_kappa.py).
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
from src.engine.e5_eigen_diag import diagnose_variant, summarize
from src.engine.e5_eigen_kappa import KAPPAS, run_kappa
from src.engine.train_base import load_checkpoint

VARIANTS = (('diag_a1_E1', 'diag', 1.0), ('volume', 'volume', None))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5_kappa')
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
    report = {'experiment': 'e5-eigen-kappa', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'config': base_config, 'tasks': split.tasks, 'kappas': list(KAPPAS),
              'variants': [{'variant': n, 'method': m, 'param': p} for n, m, p in VARIANTS],
              'provenance': provenance(), 'backbones': [], 'natural_kappa': []}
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
        for name, method, param in VARIANTS:
            natural = summarize(diagnose_variant(base_config['classifier'], split.tasks, x, y,
                                                 tx, ty, method, param))['base'][
                'ratio_test_half_over_heldout']
            report['natural_kappa'].append({'backbone_seed': seed, 'variant': name,
                                            'kappa': natural})
            grid = [(f'{name}__k{k:g}', k) for k in KAPPAS] + [(f'{name}__knatural', natural)]
            for run_name, kappa in grid:
                start = perf_counter()
                result = run_kappa(base_config['classifier'], split.tasks, x, y, tx, ty,
                                   name, method, param, kappa)
                result.update(backbone_seed=seed, run=run_name)
                tests.append(result)
                print(f'[test] seed{seed} {run_name:22s} kappa={kappa:.3f} '
                      f'avg={result["avg_acc"]:.2f} final={result["final_acc"]:.2f} '
                      f'base={result["final_base_acc"]:.2f} inc={result["final_incremental_acc"]:.2f} '
                      f'({perf_counter() - start:.0f}s)', flush=True)
        report['backbones'].append({'backbone_seed': seed, 'checkpoint': str(checkpoint),
                                    'checkpoint_sha256': feats['checkpoint_sha256']})
    report.update(test=tests, finished_utc=datetime.now(timezone.utc).isoformat(),
                  status='completed')
    write_json(output / 'results.json', report)
    print(f'Completed E5-kappa: {output / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
