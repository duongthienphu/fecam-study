"""E5-eigen step 2: rescale base-class distances by a group factor kappa.

Step 1 showed that the covariance of base classes is too tight for new images
(test d^2 about 1.2x the held-out train d^2), while incremental classes are
calibrated (ratio 1.0). Dividing the squared distance of every base class by
kappa is the same as multiplying its covariance by kappa; kappa = 1 is the
unchanged classifier. Task 0 has only base classes, so it is unaffected.
"""

import torch

from src.engine.e5 import run_incremental
from src.engine.e5_eigen import EigenFeCAM, diagnostics

KAPPAS = (0.9, 0.95, 1.0, 1.025, 1.05, 1.1, 1.2)


class KappaFeCAM(EigenFeCAM):
    """EigenFeCAM whose base-class squared distances are divided by kappa."""

    def __init__(self, method, param, kappa, base_ids, **kwargs):
        super().__init__(method, param, **kwargs)
        if kappa <= 0:
            raise ValueError('kappa must be positive')
        self.kappa = float(kappa)
        self._base_ids = torch.as_tensor(sorted(base_ids), dtype=torch.int64)

    def distances(self, features):
        result = super().distances(features)
        if self.kappa != 1.0:
            result[:, torch.isin(self.class_ids, self._base_ids)] /= self.kappa
        return result


def run_kappa(classifier_cfg, tasks, fit_x, fit_y, eval_x, eval_y, name, method, param, kappa):
    classifier = KappaFeCAM(
        method, param, kappa, tasks[0],
        transform='sqrt' if classifier_cfg.get('tukey_beta') is not None else 'none',
        normalize_features=classifier_cfg.get('normalize_features', True),
        normalize_prototypes=classifier_cfg.get('normalize_prototypes', True),
        gamma1=classifier_cfg.get('shrinkage_gamma1', 1.0),
        gamma2=classifier_cfg.get('shrinkage_gamma2', 1.0),
        device='cpu',
    )
    result = run_incremental(classifier_cfg, tasks, fit_x, fit_y, eval_x, eval_y,
                             None, None, classifier=classifier)
    for key in ('alpha_base', 'alpha_inc', 'shared_control'):
        result.pop(key)
    result.update(variant=name, method=method, param=param, kappa=float(kappa),
                  diagnostics=diagnostics(classifier, tasks, eval_x, eval_y))
    return result
