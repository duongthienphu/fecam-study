"""E5: covariance-normalization level alpha for base and incremental classes.

For each supplied backbone checkpoint (training seeds 1, 2, 3):
  1. Extract frozen-backbone features once (train without augmentation, test).
  2. Fit on the full train features and evaluate all 9 (alpha_base, alpha_inc)
     pairs on the CIFAR-100 test set at every task. alpha=(1, 1) is the E1
     classwise setting (E3 for training seeds 2 and 3).
  3. Sanity check: alpha=(1, 1) must reproduce any supplied E1/E3 classwise
     summary that used the same checkpoint.
Checkpoint, shrinkage and L2 settings are identical across all 9 pairs.
alpha is compared on test, so results are descriptive, not a tuned selection.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_experiment import (ROOT, checkpoint_sha256, load_config, make_loader, provenance,
                            validate_checkpoint, write_json)
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5 import ALPHAS, PAIRS, run_incremental
from src.engine.extract_features import extract_features
from src.engine.train_base import load_checkpoint

REGRESSION_TOLERANCE_PP = 0.1


def extract_all(data, split, config, checkpoint, device, cache_path):
    """Return cached {'train'|'test': (features, labels, rows)} for one checkpoint."""
    sha = checkpoint_sha256(checkpoint)
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location='cpu', weights_only=False)
        if cached['checkpoint_sha256'] == sha:
            print(f'Reusing cached features: {cache_path}', flush=True)
            return cached
        raise ValueError(f'{cache_path} was extracted from a different checkpoint')
    model, metadata = load_checkpoint(checkpoint, device)
    validate_checkpoint(metadata, config, split)
    out = {'checkpoint_sha256': sha}
    for source in ('train', 'test'):
        xs, ys, rows = [], [], []
        for task_id in range(len(split.tasks)):
            loader = make_loader(data, split, config, task_id, source, device)
            x, y = extract_features(model, loader, device)
            xs.append(x)
            ys.append(y)
            rows.extend(loader.dataset.indices)
        out[source] = (torch.cat(xs), torch.cat(ys), torch.tensor(rows))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    return out


def regression_check(result, e1_summary_path, checkpoint_sha):
    e1 = json.loads(Path(e1_summary_path).read_text(encoding='utf-8'))
    if e1.get('checkpoint_sha256') != checkpoint_sha:
        raise ValueError(f'{e1_summary_path} used a different checkpoint')
    expected = [s['seen_accuracy'] for s in e1['evaluation']['sessions']]
    got = [s['seen_accuracy'] for s in result['sessions']]
    diff = max(abs(a - b) for a, b in zip(expected, got))
    passed = len(expected) == len(got) and diff <= REGRESSION_TOLERANCE_PP
    if passed:
        print(f'Regression check vs E1 passed (max diff {diff:.4f} pp)', flush=True)
    else:
        # Not fatal: every E5 delta is computed against the in-run alpha=(1,1).
        print(f'WARNING: regression check FAILED; alpha=(1,1) differs from {e1_summary_path} '
              f'(max diff {diff:.4f} pp). Was it produced by older code? '
              f'summary={expected} E5={got}', flush=True)
    return {'passed': passed, 'e1_summary': str(Path(e1_summary_path).resolve()),
            'max_abs_diff_pp': diff,
            'e1_seen_accuracy': expected, 'e5_seen_accuracy': got}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True,
                        help='base.pt files, one per training seed (read from each checkpoint)')
    parser.add_argument('--e1-summaries', nargs='*', default=[],
                        help='Optional E1/E3 classwise summary.json files in any order; '
                             'matched by checkpoint hash')
    parser.add_argument('--output-dir', default='outputs/e5')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    base_config = load_config(ROOT / args.config)
    e5_cfg = base_config['e5']
    if tuple(e5_cfg['alphas']) != ALPHAS:
        raise ValueError(f'E5 alphas must be {ALPHAS}')
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'results.json').exists():
        raise FileExistsError(f'{output / "results.json"} exists; use a new --output-dir '
                              '(cached features in <dir>/features can be copied over)')
    summaries = {}
    for path in args.e1_summaries:
        summary = json.loads(Path(path).read_text(encoding='utf-8'))
        if summary['evaluation']['classifier'].get('covariance_mode') != 'classwise':
            raise ValueError(f'{path} is not a classwise FeCAM summary')
        summaries[summary['checkpoint_sha256']] = path

    split = TaskSplit(**base_config['split'])
    data_root = Path(base_config['dataset']['root'])
    data = load_cifar100(data_root if data_root.is_absolute() else ROOT / data_root)
    started = datetime.now(timezone.utc).isoformat()
    classifier_cfg = base_config['classifier']
    report = {
        'experiment': 'e5-split-covariance-norm', 'started_utc': started,
        'config': base_config, 'class_order': split.class_order, 'tasks': split.tasks,
        'class_order_sha256': hashlib.sha256(
            json.dumps(split.class_order, separators=(',', ':')).encode()).hexdigest(),
        'class_names': data['test'].features['fine_label'].names,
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
                            output / 'features' / f'seed{seed}.pt')
        sha = feats['checkpoint_sha256']
        x, y, _ = feats['train']
        tx, ty, _ = feats['test']
        by_pair = {}
        for alpha_base, alpha_inc in PAIRS:
            start = perf_counter()
            result = run_incremental(classifier_cfg, split.tasks, x, y, tx, ty,
                                     alpha_base, alpha_inc)
            result['backbone_seed'] = seed
            by_pair[(alpha_base, alpha_inc)] = result
            print(f'[test] seed{seed} alpha=({alpha_base},{alpha_inc}) '
                  f'avg={result["avg_acc"]:.2f} final={result["final_acc"]:.2f} '
                  f'base={result["final_base_acc"]:.2f} '
                  f'inc={result["final_incremental_acc"]:.2f} ({perf_counter() - start:.0f}s)',
                  flush=True)
        entry = {'backbone_seed': seed, 'checkpoint': str(checkpoint),
                 'checkpoint_sha256': sha, 'regression_check': None}
        if sha in summaries:
            entry['regression_check'] = regression_check(by_pair[(1.0, 1.0)], summaries[sha], sha)
        else:
            print(f'No E1/E3 summary for seed {seed}: regression check skipped', flush=True)
        report['backbones'].append(entry)
        tests.extend(by_pair.values())
    report.update(test=tests, finished_utc=datetime.now(timezone.utc).isoformat(),
                  status='completed')
    write_json(output / 'results.json', report)
    print(f'Completed E5: {output / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
