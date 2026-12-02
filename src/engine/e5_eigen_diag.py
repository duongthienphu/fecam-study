"""E5-eigen step 1: where does the base/incremental distance-scale gap come from?

For every class, the squared Mahalanobis distance of an image to its OWN class is
measured on four sources (same FeCAM pipeline, covariance as in the classifier):

  train_in    train images, classifier fitted on all train images (in-sample)
  test_full   test images, same classifier
  heldout     train images of one half of each class, classifier fitted on the other half
  test_half   test images, same half-fit classifier

heldout vs test_half share the fit size, so their ratio isolates what the
backbone adds: base images were seen by the backbone (held-out train images are
"easy"), incremental images were not. d^2 is also split by eigenvalue rank of
the class matrix R = L L^T into bins (top 1/32, to 1/8, to 1/2, rest of the
directions); each bin holds sum_i (u_i^T v)^2 / lambda_i, so bins add up to d^2.
"""

import numpy as np
import torch

from src.engine.e5_eigen import make_classifier

SOURCES = ('train_in', 'test_full', 'heldout', 'test_half')


def bin_edges(d):
    return [0, d // 32 or 1, d // 8 or 2, d // 2 or 3, d]


@torch.no_grad()
def own_class_stats(classifier, x, y):
    """{class_id: (median d^2, [mean d^2 per eigen bin])} for classes present in y."""
    h = torch.nn.functional.normalize(x.to(torch.float64), p=2, dim=1)
    z = torch.nn.functional.normalize(classifier._transform(h), p=2, dim=1)
    edges = bin_edges(z.shape[1])
    out = {}
    for column, class_id in enumerate(classifier.class_ids.tolist()):
        mask = y == class_id
        if not mask.any():
            continue
        residual = (z[mask] - classifier.score_prototypes[column]).T  # [d, n]
        factor = classifier.factors[column]
        d2 = torch.linalg.solve_triangular(factor, residual, upper=False).square().sum(0)
        lam, vectors = torch.linalg.eigh(factor @ factor.T)
        contribution = (vectors.flip(1).T @ residual).square() / lam.flip(0)[:, None]
        bins = [float(contribution[a:b].sum(0).mean()) for a, b in zip(edges, edges[1:])]
        out[class_id] = (float(d2.median()), bins)
    return out


def fit(cfg, x, y, method, param):
    classifier = make_classifier(cfg, method, param)
    classifier.update(x, y)
    return classifier


def half_mask(y, seed=0):
    """Boolean mask selecting a random half of every class."""
    generator = torch.Generator().manual_seed(seed)
    mask = torch.zeros(len(y), dtype=torch.bool)
    for class_id in y.unique().tolist():
        index = (y == class_id).nonzero().squeeze(1)
        mask[index[torch.randperm(len(index), generator=generator)[:len(index) // 2]]] = True
    return mask


def average(stats_list):
    return {c: (float(np.mean([s[c][0] for s in stats_list])),
                np.mean([s[c][1] for s in stats_list], axis=0).tolist())
            for c in stats_list[0]}


def diagnose_variant(cfg, tasks, x, y, tx, ty, method, param, seed=0):
    """One record per class with median d^2 and eigen-bin profile for each source."""
    full = fit(cfg, x, y, method, param)
    sources = {'train_in': own_class_stats(full, x, y),
               'test_full': own_class_stats(full, tx, ty)}
    half = half_mask(y, seed)
    held, test_half = [], []
    for fit_part in (half, ~half):
        classifier = fit(cfg, x[fit_part], y[fit_part], method, param)
        held.append(own_class_stats(classifier, x[~fit_part], y[~fit_part]))
        test_half.append(own_class_stats(classifier, tx, ty))
    sources['heldout'], sources['test_half'] = average(held), average(test_half)
    base = set(tasks[0])
    return [{'class_id': c, 'group': 'base' if c in base else 'incremental',
             **{f'd2_{s}': sources[s][c][0] for s in SOURCES},
             **{f'bins_{s}': sources[s][c][1] for s in SOURCES}}
            for c in sorted(sources['train_in'])]


def summarize(records):
    """Per group: median of class medians per source and the key ratios."""
    out = {}
    for group in ('base', 'incremental'):
        rows = [r for r in records if r['group'] == group]
        med = {s: float(np.median([r[f'd2_{s}'] for r in rows])) for s in SOURCES}
        bins = {s: np.mean([r[f'bins_{s}'] for r in rows], axis=0).tolist() for s in SOURCES}
        out[group] = {
            'n_classes': len(rows), **{f'd2_{s}': v for s, v in med.items()},
            'ratio_test_over_train_in': med['test_full'] / med['train_in'],
            'ratio_heldout_over_train_in': med['heldout'] / med['train_in'],
            'ratio_test_half_over_heldout': med['test_half'] / med['heldout'],
            'bins': bins,
            'bin_ratio_test_half_over_heldout': (np.array(bins['test_half'])
                                                 / np.array(bins['heldout'])).tolist()}
    return out
