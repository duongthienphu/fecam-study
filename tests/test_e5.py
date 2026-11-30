"""E5: partial covariance normalization and base/incremental split evaluation."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_e5 import tables  # noqa: E402
from scripts.upload_e5_to_wandb import (group_tables, pair_tables, run_payload,  # noqa: E402
                                        shared_tables)
from src.engine.e5 import PAIRS, run_incremental  # noqa: E402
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


def test_run_incremental_reports_groups_and_shared_alpha_matches_plain_fecam():
    x, y = toy(n_classes=6, n=40)
    tasks = [[0, 1, 2], [3, 4], [5]]
    train = torch.arange(len(y)) % 4 != 0
    fit_x, fit_y, vx, vy = x[train], y[train], x[~train], y[~train]
    result = run_incremental(CFG, tasks, fit_x, fit_y, vx, vy, 1.0, 1.0)
    assert [s['classes_seen'] for s in result['sessions']] == [3, 5, 6]
    assert result['sessions'][0]['incremental_accuracy'] is None
    plain = FeCAM()
    for task in tasks:
        m = torch.isin(fit_y, torch.tensor(task))
        plain.update(fit_x[m], fit_y[m])
    expected = float((plain.predict(vx) == vy).double().mean() * 100)
    assert result['final_acc'] == pytest.approx(expected)


def test_tables_are_per_seed_and_inc_only_matches_e1_at_task_zero():
    x, y = toy(n_classes=6, n=40)
    tasks = [[0, 1, 2], [3, 4], [5]]
    train = torch.arange(len(y)) % 4 != 0
    runs = []
    for seed in (1, 2):
        for a, b in PAIRS:
            run = run_incremental(CFG, tasks, x[train], y[train], x[~train], y[~train], a, b)
            runs.append(dict(run, backbone_seed=seed))
    out = tables({'tasks': tasks, 'test': runs})
    assert set(out) == {1, 2, 'mean'}
    assert [row['task'] for row in out[1]] == ['T0', 'T1', 'T2', 'Avg']
    assert 'delta_shared_a0' in out[1][0] and 'inc_a0' not in out[1][0]
    supp = tables({'tasks': tasks, 'test': runs}, 'inc_only')
    assert supp[1][0]['delta_inc_a0'] == 0 and supp[1][0]['delta_inc_a0.5'] == 0
    with pytest.raises(ValueError):
        tables({'tasks': tasks, 'test': runs[:-1]})


def test_wandb_payloads_follow_e1_e3_layout():
    x, y = toy(n_classes=6, n=40)
    tasks = [[0, 1, 2], [3, 4], [5]]
    train = torch.arange(len(y)) % 4 != 0
    runs = [dict(run_incremental(CFG, tasks, x[train], y[train], x[~train], y[~train], a, b),
                 backbone_seed=seed) for seed in (1, 2) for a, b in PAIRS]
    results = {'tasks': tasks, 'test': runs, 'class_order_sha256': 'o',
               'config': {'training': {'weight_decay': 0.0001}},
               'backbones': [{'backbone_seed': s, 'checkpoint_sha256': str(s)} for s in (1, 2)]}
    shared = shared_tables(results)
    assert len(shared['E5/seen_accuracy_by_task']) == 3 * 2 * 3
    stability = shared['E5/seed_stability']
    assert [r['seed'] for r in stability[:3]] == ['1', '2', '1–2']
    assert stability[2]['checkpoint_sha256'] is None
    assert stability[2]['final_acc_percent'] == pytest.approx(
        (stability[0]['final_acc_percent'] + stability[1]['final_acc_percent']) / 2)
    assert len({tuple(row) for table in (shared, group_tables(results), pair_tables(results))
                for row in table[next(iter(table))]}) == 3  # one column set per table
    assert len(pair_tables(results)['E5/alpha_pairs']) == 9 * 3
    history, summary = run_payload(results, 1, 1.0)
    assert summary['avg_delta_vs_alpha1_pp'] == 0
    assert 'incremental_acc_percent' not in history[0] and 'task_2_acc_percent' in history[2]


def test_kaggle_notebook_is_clean_and_compiles():
    import json
    notebook = json.loads((ROOT / 'notebooks/kaggle_e5_split_covariance_norm.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None
