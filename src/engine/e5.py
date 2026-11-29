"""E5: separate covariance-normalization levels for base and incremental classes.

Works on cached frozen-backbone features, so the 9 (alpha_base, alpha_inc) pairs
cost one feature extraction per checkpoint. Base = task-0 classes (used to train
the backbone); incremental = classes of tasks 1..T added after freezing.
"""

from itertools import product

import numpy as np
import torch

from src.evaluation.metrics import CLMetrics
from src.models.fecam import FeCAM

ALPHAS = (0.0, 0.5, 1.0)
PAIRS = tuple(product(ALPHAS, ALPHAS))  # (alpha_base, alpha_inc); 3 diagonal = shared controls


def split_validation(labels, rows, fraction, seed):
    """Stratified per-class hold-out from the train features.

    labels/rows: int arrays aligned with the cached train features; rows are the
    original CIFAR row indices, so the split does not depend on loader order.
    Returns boolean masks (fit, val).
    """
    labels, rows = np.asarray(labels), np.asarray(rows)
    rng = np.random.RandomState(seed)
    val = np.zeros(len(labels), dtype=bool)
    for class_id in np.unique(labels):
        index = np.flatnonzero(labels == class_id)
        index = index[np.argsort(rows[index], kind='stable')]
        n_val = int(round(len(index) * fraction))
        if not 0 < n_val < len(index) - 1:
            raise ValueError(f'Class {class_id}: invalid validation size {n_val}/{len(index)}')
        val[rng.permutation(index)[:n_val]] = True
    return ~val, val


def make_classifier(classifier_cfg):
    if classifier_cfg.get('covariance_mode') != 'classwise':
        raise ValueError('E5 uses classwise FeCAM only')
    return FeCAM(
        covariance_mode='classwise',
        transform='sqrt' if classifier_cfg.get('tukey_beta') is not None else 'none',
        normalize_features=classifier_cfg.get('normalize_features', True),
        normalize_prototypes=classifier_cfg.get('normalize_prototypes', True),
        gamma1=classifier_cfg.get('shrinkage_gamma1', 1.0),
        gamma2=classifier_cfg.get('shrinkage_gamma2', 1.0),
        device='cpu',
    )


def run_incremental(classifier_cfg, tasks, fit_x, fit_y, eval_x, eval_y, alpha_base, alpha_inc):
    """Learn tasks in order and evaluate on seen classes after each one.

    Mirrors the evaluate loop of scripts/run_experiment.py (seen accuracy is the
    task-size weighted mean of per-task accuracies) and adds per-group accuracy.
    """
    fit_y, eval_y = torch.as_tensor(fit_y), torch.as_tensor(eval_y)
    eval_np = eval_y.numpy()
    base_classes = set(tasks[0])
    task_of = {c: t for t, task in enumerate(tasks) for c in task}
    task_sizes = [len(task) for task in tasks]
    classifier = make_classifier(classifier_cfg)
    metrics = CLMetrics(len(tasks), task_sizes=task_sizes)
    sessions = []
    for task_id, task in enumerate(tasks):
        mask = torch.isin(fit_y, torch.tensor(task))
        classifier.update(fit_x[mask], fit_y[mask],
                          corr_norm_alpha=alpha_base if task_id == 0 else alpha_inc)
        seen = np.isin(eval_np, [c for t in tasks[:task_id + 1] for c in t])
        prediction = classifier.predict(eval_x[torch.from_numpy(seen)]).numpy()
        truth = eval_np[seen]
        correct = prediction == truth
        eval_task = np.array([task_of[int(c)] for c in truth])
        task_accuracies = [float(np.mean(correct[eval_task == t]) * 100) for t in range(task_id + 1)]
        metrics.update(task_id, task_accuracies)
        is_base = np.isin(truth, list(base_classes))
        per_class = {int(c): float(np.mean(correct[truth == c]) * 100) for c in np.unique(truth)}
        sessions.append({
            'task': task_id,
            'classes_seen': sum(task_sizes[:task_id + 1]),
            'task_accuracies': task_accuracies,
            'seen_accuracy': float(np.average(task_accuracies, weights=task_sizes[:task_id + 1])),
            'base_accuracy': float(np.mean(correct[is_base]) * 100),
            'incremental_accuracy': (float(np.mean(correct[~is_base]) * 100)
                                     if (~is_base).any() else None),
            'per_class_accuracy': per_class,
        })
    final = metrics.compute()
    return {
        'alpha_base': alpha_base, 'alpha_inc': alpha_inc,
        'shared_control': alpha_base == alpha_inc,
        'avg_acc': float(final['avg_acc']), 'final_acc': sessions[-1]['seen_accuracy'],
        'final_base_acc': sessions[-1]['base_accuracy'],
        'final_incremental_acc': sessions[-1]['incremental_accuracy'],
        'sessions': sessions,
    }


def _rank_key(result):
    # Higher Final, then higher Avg; ties prefer a shared level, then alphas near (1, 1) (paper).
    return (result['final_acc'], result['avg_acc'], result['shared_control'],
            -abs(1 - result['alpha_base']) - abs(1 - result['alpha_inc']))


def select(results):
    """Pick the best shared level (diagonal pairs) and best pair (all 9) on validation."""
    if sorted((r['alpha_base'], r['alpha_inc']) for r in results) != sorted(PAIRS):
        raise ValueError('Selection needs exactly the 9 E5 validation pairs')
    best_shared = max((r for r in results if r['shared_control']), key=_rank_key)
    best_pair = max(results, key=_rank_key)
    return {
        'criterion': 'validation final_acc; ties: avg_acc, shared level, alphas closest to 1',
        'shared': [best_shared['alpha_base'], best_shared['alpha_inc']],
        'pair': [best_pair['alpha_base'], best_pair['alpha_inc']],
        'pair_is_shared': best_pair['shared_control'],
    }
