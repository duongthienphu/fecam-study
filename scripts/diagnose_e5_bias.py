"""E5 step 0: is the alpha effect better discrimination or just a base/incremental bias shift?

For each backbone seed and shared alpha (alpha_base = alpha_inc), at every task, on the
CIFAR-100 test images of seen classes:
  acc_seen / acc_base / acc_inc   ordinary FeCAM accuracy (as in E5)
  within_base                    base images, argmin over base classes only
  within_inc                     incremental images, argmin over incremental classes only
  base_to_inc                    % of base images predicted as an incremental class
  inc_to_base                    % of incremental images predicted as a base class
  group_known                    accuracy if the group (base/inc) of each image were known
                                 = upper bound for any base/inc bias correction (direction A)

If within_* do not improve when alpha < 1, alpha only moves the bias between groups.
Features are cached per checkpoint (same cache format as run_e5.py).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_e5 import extract_all
from run_experiment import ROOT, load_config, validate_checkpoint, write_json
from src.data.datasets import load_cifar100
from src.data.task_split import TaskSplit
from src.engine.e5 import make_classifier
from src.engine.train_base import load_checkpoint

ALPHAS = (0.0, 0.5, 1.0)


def diagnose(classifier_cfg, tasks, x, y, tx, ty, alpha):
    y, ty = torch.as_tensor(y), torch.as_tensor(ty)
    ty_np = ty.numpy()
    base = np.array(tasks[0])
    classifier = make_classifier(classifier_cfg)
    rows = []
    for task_id, task in enumerate(tasks):
        mask = torch.isin(y, torch.tensor(task))
        classifier.update(x[mask], y[mask], corr_norm_alpha=alpha)
        seen = np.isin(ty_np, [c for t in tasks[:task_id + 1] for c in t])
        dist = classifier.distances(tx[torch.from_numpy(seen)]).numpy()
        truth = ty_np[seen]
        ids = classifier.class_ids.numpy()
        col_base = np.isin(ids, base)
        is_base = np.isin(truth, base)
        pred = ids[dist.argmin(1)]
        correct = pred == truth
        row = {'task': task_id, 'acc_seen': 100 * correct.mean(),
               'acc_base': 100 * correct[is_base].mean()}
        pred_wb = ids[col_base][dist[is_base][:, col_base].argmin(1)]
        row['within_base'] = 100 * np.mean(pred_wb == truth[is_base])
        row['base_to_inc'] = 100 * np.mean(~np.isin(pred[is_base], base))
        if task_id:
            inc = ~is_base
            pred_wi = ids[~col_base][dist[inc][:, ~col_base].argmin(1)]
            row['acc_inc'] = 100 * correct[inc].mean()
            row['within_inc'] = 100 * np.mean(pred_wi == truth[inc])
            row['inc_to_base'] = 100 * np.mean(np.isin(pred[inc], base))
            row['group_known'] = 100 * (np.sum(pred_wb == truth[is_base])
                                        + np.sum(pred_wi == truth[inc])) / len(truth)
        rows.append({k: float(v) if k != 'task' else v for k, v in row.items()})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/e5_split_covariance_norm.yaml')
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--output-dir', default='outputs/e5b')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    config = load_config(ROOT / args.config)
    split = TaskSplit(**config['split'])
    data_root = Path(config['dataset']['root'])
    data = load_cifar100(data_root if data_root.is_absolute() else ROOT / data_root)
    out = Path(args.output_dir)
    out = out if out.is_absolute() else ROOT / out
    report = {'tasks': split.tasks, 'seeds': {}}
    for checkpoint in args.checkpoints:
        checkpoint = Path(checkpoint).resolve()
        _, metadata = load_checkpoint(checkpoint, 'cpu')
        seed = metadata['config']['seed']
        seed_config = dict(config, seed=seed)
        validate_checkpoint(metadata, seed_config, split)
        feats = extract_all(data, split, seed_config, checkpoint, args.device,
                            out / 'features' / f'seed{seed}.pt')
        x, y, _ = feats['train']
        tx, ty, _ = feats['test']
        report['seeds'][seed] = {'checkpoint_sha256': feats['checkpoint_sha256']}
        for alpha in ALPHAS:
            rows = diagnose(config['classifier'], split.tasks, x, y, tx, ty, alpha)
            report['seeds'][seed][str(alpha)] = rows
            last = rows[-1]
            print(f'seed{seed} alpha={alpha}: T5 seen={last["acc_seen"]:.2f} '
                  f'base={last["acc_base"]:.2f} inc={last["acc_inc"]:.2f} | '
                  f'within base={last["within_base"]:.2f} inc={last["within_inc"]:.2f} | '
                  f'base->inc={last["base_to_inc"]:.2f} inc->base={last["inc_to_base"]:.2f} | '
                  f'group known={last["group_known"]:.2f}', flush=True)
    write_json(out / 'diagnosis.json', report)
    print(f'Wrote {out / "diagnosis.json"}')


if __name__ == '__main__':
    sys.exit(main())
