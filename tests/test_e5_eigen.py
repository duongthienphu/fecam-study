"""E5-eigen: eigenvalue-based covariance normalization."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.e5_eigen import VARIANTS, EigenFeCAM, reshape_spectrum, run_variant  # noqa: E402
from src.models.fecam import FeCAM  # noqa: E402
from tests.test_e5 import CFG, toy  # noqa: E402


def spd(d=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g, dtype=torch.float64)
    return a @ a.T + 0.1 * torch.eye(d, dtype=torch.float64)


def test_spectrum_transforms():
    s = spd()
    lam = torch.linalg.eigvalsh(s)
    trace = torch.linalg.eigvalsh(reshape_spectrum(s, 'trace', None))
    assert trace.mean().item() == pytest.approx(1.0)
    volume = torch.linalg.eigvalsh(reshape_spectrum(s, 'volume', None))
    assert volume.log().sum().item() == pytest.approx(0.0, abs=1e-9)
    torch.testing.assert_close(reshape_spectrum(s, 'power', 1.0), s)
    torch.testing.assert_close(reshape_spectrum(s, 'power', 0.0),
                               torch.eye(12, dtype=torch.float64))
    low = torch.linalg.eigvalsh(reshape_spectrum(s, 'lowrank', 3))
    torch.testing.assert_close(low[-3:], lam[-3:])
    assert torch.allclose(low[:-3], lam[:-3].mean())
    assert low.sum().item() == pytest.approx(lam.sum().item())  # trace preserved
    with pytest.raises(ValueError):
        reshape_spectrum(s, 'lowrank', 12)


def test_diag_and_power_one_match_fecam():
    x, y = toy()
    ref1, ref0 = FeCAM(), FeCAM(corr_norm_alpha=0.0)
    ref1.update(x, y)
    ref0.update(x, y)
    for method, param, ref in (('diag', 1.0, ref1), ('diag', 0.0, ref0), ('power', 1.0, ref0)):
        model = EigenFeCAM(method, param)
        model.update(x, y)
        torch.testing.assert_close(model.distances(x), ref.distances(x), rtol=1e-6, atol=1e-8)


def test_run_variant_reports_diagnostics():
    x, y = toy(n_classes=6)
    tasks = [[0, 1, 2], [3, 4], [5]]
    result = run_variant(CFG, tasks, x, y, x, y, 'trace', 'trace', None)
    assert len(result['sessions']) == 3 and result['variant'] == 'trace'
    d = result['diagnostics']
    assert {'own_d2_base_median', 'own_d2_inc_median', 'base_group_known_acc',
            'inc_group_known_acc', 'base_to_inc', 'inc_to_base'} <= d.keys()
    # the group-known accuracy cannot be lower than the unrestricted one
    assert d['base_group_known_acc'] >= result['final_base_acc'] - 1e-9


def test_variant_names_are_unique_and_include_reference():
    names = [v[0] for v in VARIANTS]
    assert len(set(names)) == len(names) and 'diag_a1_E1' in names


@pytest.mark.parametrize('name', ['kaggle_e5_eigen_normalization', 'kaggle_e5_eigen_diagnosis', 'kaggle_e5_kappa', 'kaggle_e5_sweep'])
def test_notebook_is_clean_and_compiles(name):
    path = ROOT / f'notebooks/{name}.ipynb'
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None


def test_report_tables_cover_every_variant_and_seed():
    from scripts.report_e5_eigen import diagnostics_rows, tables
    x, y = toy(n_classes=6)
    tasks = [[0, 1, 2], [3, 4], [5]]
    variants = (('diag_a1_E1', 'diag', 1.0), ('trace', 'trace', None))
    test = []
    for seed in (1, 2):
        for name, method, param in variants:
            r = run_variant(CFG, tasks, x, y, x, y, name, method, param)
            r['backbone_seed'] = seed
            test.append(r)
    results = {'test': test, 'tasks': tasks,
               'variants': [{'variant': n} for n, _, _ in variants]}
    out = tables(results)
    assert set(out) == {1, 2, 'mean'}
    assert out['mean'][0]['delta_Final'] == 0 and out['mean'][1]['Final_sd'] is not None
    assert len(diagnostics_rows(results)) == 4


def test_diagnosis_bins_add_up_and_summary_has_both_groups():
    from src.engine.e5_eigen_diag import diagnose_variant, fit, own_class_stats, summarize
    x, y = toy(n_classes=6, n=40)
    tasks = [[0, 1, 2], [3, 4, 5]]
    clf = fit(CFG, x, y, 'diag', 1.0)
    for d2, bins in own_class_stats(clf, x, y).values():
        assert len(bins) == 4 and all(b >= 0 for b in bins) and d2 > 0
    records = diagnose_variant(CFG, tasks, x, y, x, y, 'volume', None)
    assert len(records) == 6 and {r['group'] for r in records} == {'base', 'incremental'}
    summary = summarize(records)
    assert summary['base']['n_classes'] == 3
    assert summary['base']['ratio_test_over_train_in'] == pytest.approx(1.0)  # test == train


def test_kappa_divides_only_base_distances():
    from src.engine.e5_eigen_kappa import KappaFeCAM
    x, y = toy(n_classes=6)
    plain = EigenFeCAM('diag', 1.0)
    scaled = KappaFeCAM('diag', 1.0, 1.25, [0, 1, 2])
    plain.update(x, y)
    scaled.update(x, y)
    a, b = plain.distances(x), scaled.distances(x)
    torch.testing.assert_close(b[:, :3], a[:, :3] / 1.25)
    torch.testing.assert_close(b[:, 3:], a[:, 3:])
    with pytest.raises(ValueError):
        KappaFeCAM('diag', 1.0, 0.0, [0])


def test_kappa_report_selects_on_one_seed():
    from scripts.report_e5_kappa import selection, tables
    from src.engine.e5_eigen_kappa import run_kappa
    x, y = toy(n_classes=6)
    tasks = [[0, 1, 2], [3, 4], [5]]
    kappas = [1.0, 1.2]
    test = []
    for seed in (1, 2):
        for k in (*kappas, 1.1):
            r = run_kappa(CFG, tasks, x, y, x, y, 'diag_a1_E1', 'diag', 1.0, k)
            r.update(backbone_seed=seed,
                     run='diag_a1_E1__knatural' if k == 1.1 else f'diag_a1_E1__k{k:g}')
            test.append(r)
    results = {'test': test, 'kappas': kappas, 'variants': [{'variant': 'diag_a1_E1'}]}
    out = tables(results)
    assert set(out) == {1, 2, 'mean'} and out[1][0]['delta_Final'] == 0
    rows = selection(results)
    assert len(rows) == 2 and rows[0]['selected_on_seed'] == 1
    assert rows[0]['selected_kappa'] in kappas


def test_sweep_grid_and_alpha_above_one():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from scripts.run_e5_sweep import ALPHAS, GAMMAS, grid, run_name
    runs = [run_name(v, a, g) for v, _, a, g in grid()]
    assert len(runs) == len(set(runs)) == len(GAMMAS) * (len(ALPHAS) + 1)
    assert 'diag__a1_g1' in runs and any('a2_' in r for r in runs)
    x, y = toy()
    base, steep = EigenFeCAM('diag', 1.0), EigenFeCAM('diag', 2.0)
    base.update(x, y)
    steep.update(x, y)
    assert not torch.allclose(base.distances(x), steep.distances(x))
