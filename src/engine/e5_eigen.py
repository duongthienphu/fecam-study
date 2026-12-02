"""E5-eigen: normalize each class covariance through its eigenvalues.

Eq. (7) divides the shrunk covariance S by its diagonal, which depends on the
coordinate axes. Here S = U diag(lam) U^T is reshaped in its own eigenbasis,
which does not depend on the axes:

  diag    D^(-a/2) S D^(-a/2)  (E1 = diag 1, plain S = diag 0), via FeCAM itself
  trace   lam / mean(lam)             every class gets mean eigenvalue 1
  volume  lam / geometric_mean(lam)   every class gets det = 1 (shape only)
  power   lam ** p                    p=1 is S, p=0 is the identity (Euclidean)
  lowrank keep the k largest lam, replace the rest by their mean (PPCA-like)

Scoring is still the distance-only Eq. (10): v^T R^-1 v.
"""

import numpy as np
import torch

from src.engine.e5 import run_incremental
from src.models.fecam import FeCAM

# (name, method, parameter); diag 1 is the E1 reference, diag 0 keeps S unchanged.
VARIANTS = (
    ('diag_a1_E1', 'diag', 1.0), ('diag_a0', 'diag', 0.0),
    ('trace', 'trace', None), ('volume', 'volume', None),
    ('power_p0', 'power', 0.0), ('power_p0.5', 'power', 0.5), ('power_p1', 'power', 1.0),
    ('lowrank_k16', 'lowrank', 16), ('lowrank_k64', 'lowrank', 64),
    ('lowrank_k128', 'lowrank', 128),
)
REFERENCE = 'diag_a1_E1'


def reshape_spectrum(shrunk, method, param):
    """Return U diag(f(lam)) U^T for a symmetric positive definite matrix."""
    lam, vectors = torch.linalg.eigh(shrunk)  # ascending
    lam = lam.clamp_min(torch.finfo(lam.dtype).tiny)
    if method == 'trace':
        lam = lam / lam.mean()
    elif method == 'volume':
        lam = lam / lam.log().mean().exp()
    elif method == 'power':
        lam = lam ** param
    elif method == 'lowrank':
        k = int(param)
        if not 0 < k < lam.numel():
            raise ValueError(f'lowrank k must be in (0, {lam.numel()})')
        lam = lam.clone()
        lam[:-k] = lam[:-k].mean()
    else:
        raise ValueError(f'unknown spectrum method {method!r}')
    out = (vectors * lam) @ vectors.T
    return (out + out.T) / 2


class EigenFeCAM(FeCAM):
    """Classwise FeCAM whose covariance is normalized through eigenvalues."""

    def __init__(self, method, param=None, **kwargs):
        super().__init__(covariance_mode='classwise', **kwargs)
        self.method, self.param = method, param

    def _build_factor(self, covariance, class_id, alpha):
        if self.method == 'diag':
            return super()._build_factor(covariance, class_id, self.param)
        shrunk = reshape_spectrum(self._shrink(covariance, class_id), self.method, self.param)
        return self._cholesky(shrunk, class_id)


def make_classifier(classifier_cfg, method, param):
    return EigenFeCAM(
        method, param,
        transform='sqrt' if classifier_cfg.get('tukey_beta') is not None else 'none',
        normalize_features=classifier_cfg.get('normalize_features', True),
        normalize_prototypes=classifier_cfg.get('normalize_prototypes', True),
        gamma1=classifier_cfg.get('shrinkage_gamma1', 1.0),
        gamma2=classifier_cfg.get('shrinkage_gamma2', 1.0),
        device='cpu',
    )


def diagnostics(classifier, tasks, eval_x, eval_y):
    """Scale and group bias at the last task, on test features.

    own_d2_*: median squared distance of a test image to its own class.
    *_group_known: accuracy when the argmin is restricted to the true group.
    base_to_inc / inc_to_base: share of images assigned to the other group.
    """
    y = torch.as_tensor(eval_y)
    distances = classifier.distances(eval_x)
    ids = classifier.class_ids
    column = {int(c): i for i, c in enumerate(ids)}
    is_base_class = torch.isin(ids, torch.tensor(tasks[0]))
    is_base = torch.isin(y, torch.tensor(tasks[0]))
    own = distances[torch.arange(len(y)), torch.tensor([column[int(c)] for c in y])]
    predicted = ids[distances.argmin(dim=1)]
    pred_base = torch.isin(predicted, torch.tensor(tasks[0]))
    out = {}
    for name, rows, columns in (('base', is_base, is_base_class), ('inc', ~is_base, ~is_base_class)):
        masked = distances[rows][:, columns]
        known = ids[columns][masked.argmin(dim=1)]
        out[f'own_d2_{name}_median'] = float(own[rows].median())
        out[f'{name}_group_known_acc'] = float((known == y[rows]).double().mean() * 100)
    out['base_to_inc'] = float((~pred_base[is_base]).double().mean() * 100)
    out['inc_to_base'] = float(pred_base[~is_base].double().mean() * 100)
    return out


def run_variant(classifier_cfg, tasks, fit_x, fit_y, eval_x, eval_y, name, method, param):
    classifier = make_classifier(classifier_cfg, method, param)
    result = run_incremental(classifier_cfg, tasks, fit_x, fit_y, eval_x, eval_y,
                             None, None, classifier=classifier)
    for key in ('alpha_base', 'alpha_inc', 'shared_control'):
        result.pop(key)
    result.update(variant=name, method=method, param=param,
                  diagnostics=diagnostics(classifier, tasks, eval_x, eval_y))
    return result
