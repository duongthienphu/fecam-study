"""E5: partial covariance normalization and base/incremental split evaluation."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.e5 import PAIRS, run_incremental, select, split_validation  # noqa: E402
from src.models.fecam import FeCAM  # noqa: E402

CFG = {'covariance_mode': 'classwise', 'tukey_beta': 0.5, 'normalize_features': True,
       'normalize_prototypes': True, 'shrinkage_gamma1': 1.0, 'shrinkage_gamma2': 1.0}


def toy(n_classes=6, n=30, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.rand(n_classes, d, generator=g) * 3
    scales = torch.rand(n_classes, d, generator=g) * 2 + 0.1
    x = torch.cat([(centers[c] + scales[c] * torch.randn(n, d, generator=g)).abs()
                   for c in range(n_classes)])
    y = torch.arange(n_classes).repeat_interleave(n)
    return x, y


def test_alpha_one_and_zero_match_boolean_normalization():
    x, y = toy()
    for alpha, flag in ((1.0, True), (0.0, False)):
        ref = FeCAM(correlation_normalization=flag)
        ref.update(x, y)
        new = FeCAM()
        new.update(x, y, corr_norm_alpha=alpha)
        assert torch.equal(ref.factors, new.factors)
        assert torch.equal(ref.predict(x), new.predict(x))


def test_partial_alpha_matches_formula():
    x, y = toy(n_classes=2)
    model = FeCAM(transform='none', normalize_features=False, normalize_prototypes=False,
                  corr_norm_alpha=0.5)
    model.update(x, y)
    z = x[y == 0].double()
    s = torch.cov(z.T)
    d = s.shape[0]
    eye = torch.eye(d, dtype=s.dtype)
    v1 = s.diagonal().mean()
    v2 = (s.sum() - s.diagonal().sum()) / (d * (d - 1))
    s = s + v1 * eye + v2 * (1 - eye)
    dm = torch.diag(s.diagonal().pow(-0.25))  # D^(-alpha/2), alpha = 0.5
    r = dm @ s @ dm
    torch.testing.assert_close(model.factors[0] @ model.factors[0].T, (r + r.T) / 2)


def test_override_only_affects_classes_in_that_update():
    x, y = toy()
    model = FeCAM()
    model.update(x[y < 3], y[y < 3], corr_norm_alpha=0.0)
    model.update(x[y >= 3], y[y >= 3], corr_norm_alpha=1.0)
    assert model.corr_norm_alpha_used.tolist() == [0, 0, 0, 1, 1, 1]
    ref0, ref1 = FeCAM(corr_norm_alpha=0.0), FeCAM()
    ref0.update(x[y < 3], y[y < 3])
    ref1.update(x[y >= 3], y[y >= 3])
    assert torch.equal(model.factors[:3], ref0.factors)
    assert torch.equal(model.factors[3:], ref1.factors)


def test_invalid_alpha_and_shared_override_are_rejected():
    x, y = toy()
    with pytest.raises(ValueError):
        FeCAM(corr_norm_alpha=1.5)
    with pytest.raises(ValueError):
        FeCAM(correlation_normalization=False, corr_norm_alpha=0.5)
    with pytest.raises(ValueError):
        FeCAM(covariance_mode='shared').update(x, y, corr_norm_alpha=0.5)


def test_split_validation_is_stratified_disjoint_and_deterministic():
    labels = np.repeat(np.arange(5), 500)
    rows = np.random.RandomState(9).permutation(len(labels))
    fit, val = split_validation(labels, rows, 0.1, seed=3)
    assert not (fit & val).any() and (fit | val).all()
    assert (np.bincount(labels[val]) == 50).all()
    # Same rows in a different order give the same held-out rows.
    order = np.random.RandomState(1).permutation(len(labels))
    _, val2 = split_validation(labels[order], rows[order], 0.1, seed=3)
    assert set(rows[val]) == set(rows[order][val2])
    _, val3 = split_validation(labels, rows, 0.1, seed=4)
    assert set(rows[val]) != set(rows[val3])


def test_run_incremental_reports_groups_and_shared_alpha_matches_plain_fecam():
    x, y = toy(n_classes=6, n=40)
    fit, val = split_validation(y.numpy(), np.arange(len(y)), 0.25, seed=0)
    tasks = [[0, 1, 2], [3, 4], [5]]
    fit_x, fit_y = x[torch.from_numpy(fit)], y[torch.from_numpy(fit)]
    result = run_incremental(CFG, tasks, fit_x, fit_y,
                             x[torch.from_numpy(val)], y[torch.from_numpy(val)], 1.0, 1.0)
    assert [s['classes_seen'] for s in result['sessions']] == [3, 5, 6]
    assert result['sessions'][0]['incremental_accuracy'] is None
    plain = FeCAM()
    for task in tasks:
        m = torch.isin(fit_y, torch.tensor(task))
        plain.update(fit_x[m], fit_y[m])
    vx, vy = x[torch.from_numpy(val)], y[torch.from_numpy(val)]
    expected = float((plain.predict(vx) == vy).double().mean() * 100)
    assert result['final_acc'] == pytest.approx(expected)


def test_select_prefers_shared_on_ties_and_needs_all_pairs():
    results = [{'alpha_base': b, 'alpha_inc': i, 'shared_control': b == i,
                'final_acc': 50.0, 'avg_acc': 60.0} for b, i in PAIRS]
    choice = select(results)
    assert choice['shared'] == [1.0, 1.0] and choice['pair'] == [1.0, 1.0]
    results[1]['final_acc'] = 51.0  # (0, 0.5)
    choice = select(results)
    assert choice['pair'] == [0.0, 0.5] and not choice['pair_is_shared']
    with pytest.raises(ValueError):
        select(results[:8])


def test_kaggle_notebook_is_clean_and_compiles():
    import json
    notebook = json.loads((ROOT / 'notebooks/kaggle_e5_split_covariance_norm.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None
