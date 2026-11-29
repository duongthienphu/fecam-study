"""E5: choose covariance-normalization levels for base/incremental classes.

For each supplied checkpoint (default: training seed 1):
  1. Extract frozen-backbone features once (train without augmentation, test).
  2. Optional sanity check: alpha=(1, 1) on full train must reproduce the E1
     classwise summary for that checkpoint (same pipeline, cached features).
  3. For each validation split seed: hold out val_fraction of train images per
     class, fit on the rest, score the 9 (alpha_base, alpha_inc) pairs on val and
     select the best shared level and best pair. selection.json is written
     before any test evaluation of the selected configs.
  4. Refit the selected configs on 100% of train and evaluate on test.
Checkpoint, shrinkage and L2 settings are identical across all configs.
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
from src.engine.e5 import ALPHAS, PAIRS, run_incremental, select, split_validation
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
    if len(expected) != len(got) or diff > REGRESSION_TOLERANCE_PP:
        raise AssertionError(f'E5 alpha=(1,1) does not reproduce E1: E1={expected}, E5={got}')
    print(f'Regression check vs E1 passed (max diff {diff:.4f} pp)', flush=True)
    return {'e1_summary': str(Path(e1_summary_path).resolve()), 'max_abs_diff_pp': diff,
            'e1_seen_accuracy': expected, 'e5_seen_accuracy': got}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True,
                        help='base.pt files; the training seed is read from each checkpoint')
    parser.add_argument('--e1-summaries', nargs='*', default=[],
                        help='Optional E1/E3 classwise summary.json per checkpoint, same order')
    parser.add_argument('--output-dir', default='outputs/e5')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    if args.e1_summaries and len(args.e1_summaries) != len(args.checkpoints):
        parser.error('--e1-summaries needs one summary per checkpoint')

    base_config = load_config(ROOT / args.config)
    e5_cfg = base_config['e5']
    if tuple(e5_cfg['alphas']) != ALPHAS:
        raise ValueError(f'E5 alphas must be {ALPHAS}')
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    for name in ('selection.json', 'results.json'):
        if (output / name).exists():
            raise FileExistsError(f'{output / name} exists; use a new --output-dir '
                                  '(cached features in <dir>/features can be copied over)')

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
    features = {}
    for index, checkpoint in enumerate(args.checkpoints):
        checkpoint = Path(checkpoint).resolve()
        _, metadata = load_checkpoint(checkpoint, 'cpu')
        seed = metadata['config']['seed']
        config = dict(base_config, seed=seed)
        validate_checkpoint(metadata, config, split)
        feats = extract_all(data, split, config, checkpoint, args.device,
                            output / 'features' / f'seed{seed}.pt')
        features[seed] = feats
        entry = {'backbone_seed': seed, 'checkpoint': str(checkpoint),
                 'checkpoint_sha256': feats['checkpoint_sha256'], 'regression_check': None}
        if args.e1_summaries:
            x, y, _ = feats['train']
            tx, ty, _ = feats['test']
            sanity = run_incremental(classifier_cfg, split.tasks, x, y, tx, ty, 1.0, 1.0)
            entry['regression_check'] = regression_check(
                sanity, args.e1_summaries[index], feats['checkpoint_sha256'])
        report['backbones'].append(entry)

    # Validation and selection (no test data is touched here).
    validation, selections = [], []
    for seed, feats in features.items():
        x, y, rows = feats['train']
        for split_seed in e5_cfg['val_split_seeds']:
            fit, val = split_validation(y.numpy(), rows.numpy(), e5_cfg['val_fraction'], split_seed)
            fit, val = torch.from_numpy(fit), torch.from_numpy(val)
            results = []
            for alpha_base, alpha_inc in PAIRS:
                start = perf_counter()
                result = run_incremental(classifier_cfg, split.tasks, x[fit], y[fit],
                                         x[val], y[val], alpha_base, alpha_inc)
                result.update(backbone_seed=seed, split_seed=split_seed, stage='validation')
                results.append(result)
                print(f'[val] seed{seed} split{split_seed} alpha=({alpha_base},{alpha_inc}) '
                      f'final={result["final_acc"]:.2f} base={result["final_base_acc"]:.2f} '
                      f'inc={result["final_incremental_acc"]:.2f} ({perf_counter() - start:.0f}s)',
                      flush=True)
            validation.extend(results)
            selections.append(dict(select(results), backbone_seed=seed, split_seed=split_seed))
    write_json(output / 'selection.json', {'selected_utc': datetime.now(timezone.utc).isoformat(),
                                           'selections': selections})
    print(json.dumps(selections, indent=1), flush=True)

    # Test: refit selected configs on 100% of train.
    test_cache = {}
    for choice in selections:
        seed = choice['backbone_seed']
        x, y, _ = features[seed]['train']
        tx, ty, _ = features[seed]['test']
        for role in ('shared', 'pair'):
            key = (seed, *choice[role])
            if key not in test_cache:
                test_cache[key] = run_incremental(classifier_cfg, split.tasks, x, y, tx, ty,
                                                  *choice[role])
                test_cache[key].update(backbone_seed=seed, stage='test')
                print(f'[test] seed{seed} alpha={tuple(choice[role])} '
                      f'final={test_cache[key]["final_acc"]:.2f}', flush=True)
    report.update(
        validation=validation, selection=selections,
        test=list(test_cache.values()),
        finished_utc=datetime.now(timezone.utc).isoformat(), status='completed',
    )
    write_json(output / 'results.json', report)
    print(f'Completed E5: {output / "results.json"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
