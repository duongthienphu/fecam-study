"""E5b: how much accuracy is lost when the backbone is trained on 20 base classes, not 50.

Both protocols share the five incremental tasks (10 classes each) and the first 20 base
classes, so everything here works on ORIGINAL CIFAR-100 class ids, which are comparable
across the B20 and B50 splits (the split positions are not).
"""

import numpy as np
import torch

from src.engine.e5 import make_classifier

METRICS = ('acc_seen', 'acc_base', 'acc_shared_base', 'acc_inc', 'within_shared_base',
           'within_inc', 'base_to_inc', 'inc_to_base', 'group_known')


def _pct(mask):
    return float(100 * np.mean(mask)) if len(mask) else None


def evaluate(classifier_cfg, tasks, shared_base, x, y, tx, ty, alpha):
    """Learn `tasks` (lists of original class ids) in order with a shared alpha.

    Per task, on the test images of seen classes:
      acc_seen / acc_base / acc_inc  ordinary accuracy (base = this protocol's task 0)
      acc_shared_base                accuracy on the `shared_base` classes (all seen classes compete)
      within_shared_base             shared-base images, argmin over shared-base classes only
      within_inc                     incremental images, argmin over incremental classes only
      base_to_inc / inc_to_base      % of base (incremental) images predicted as the other group
      group_known                    accuracy if each image's group were known (upper bound)
    """
    y, ty = torch.as_tensor(y), torch.as_tensor(ty)
    ty_np = ty.numpy()
    base, shared = np.array(tasks[0]), np.array(shared_base)
    classifier = make_classifier(classifier_cfg)
    sessions = []
    for task_id, task in enumerate(tasks):
        mask = torch.isin(y, torch.tensor(task))
        classifier.update(x[mask], y[mask], corr_norm_alpha=alpha)
        seen = np.isin(ty_np, [c for t in tasks[:task_id + 1] for c in t])
        dist = classifier.distances(tx[torch.from_numpy(seen)]).numpy()
        truth = ty_np[seen]
        ids = classifier.class_ids.numpy()
        pred = ids[dist.argmin(1)]
        correct = pred == truth
        is_base, is_shared = np.isin(truth, base), np.isin(truth, shared)
        col_base, col_shared = np.isin(ids, base), np.isin(ids, shared)
        within_shared = ids[col_shared][dist[is_shared][:, col_shared].argmin(1)] == truth[is_shared]
        within_base = ids[col_base][dist[is_base][:, col_base].argmin(1)] == truth[is_base]
        row = {'task': task_id, 'classes_seen': int(len(ids)),
               'acc_seen': _pct(correct), 'acc_base': _pct(correct[is_base]),
               'acc_shared_base': _pct(correct[is_shared]),
               'within_shared_base': _pct(within_shared),
               'base_to_inc': _pct(~np.isin(pred[is_base], base)),
               'acc_inc': None, 'within_inc': None, 'inc_to_base': None, 'group_known': None}
        inc = ~is_base
        if inc.any():
            within_inc = ids[~col_base][dist[inc][:, ~col_base].argmin(1)] == truth[inc]
            row.update(acc_inc=_pct(correct[inc]), within_inc=_pct(within_inc),
                       inc_to_base=_pct(np.isin(pred[inc], base)),
                       group_known=100 * (within_base.sum() + within_inc.sum()) / len(truth))
        row['per_class_accuracy'] = {int(c): _pct(correct[truth == c]) for c in np.unique(truth)}
        sessions.append(row)
    return sessions
