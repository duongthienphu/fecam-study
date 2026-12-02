"""E5b: base of 20 classes that keeps the E5 incremental tasks."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from scripts.report_e5b import BACKBONES, index, per_class_rows, tables  # noqa: E402
from scripts.run_experiment import load_config  # noqa: E402
from src.data.task_split import TaskSplit  # noqa: E402
from src.engine.e5b import METRICS, evaluate  # noqa: E402
from tests.test_e5 import CFG, toy  # noqa: E402


def test_skip_classes_keeps_e5_incremental_tasks():
    b50 = TaskSplit()
    b20 = TaskSplit(initial_classes=20, skip_classes=30)
    original = lambda split: [[split.class_order[i] for i in t] for t in split.tasks]
    assert len(b20.class_order) == 70 and len(b20.tasks) == 6
    assert original(b20)[0] == original(b50)[0][:20]
    assert original(b20)[1:] == original(b50)[1:]
    assert b20.tasks[1] == list(range(20, 30))
    assert TaskSplit(initial_classes=50).class_order == b50.class_order  # default unchanged


def test_e5b_config_is_valid():
    config = load_config(ROOT / 'configs/experiments/e5b_base20.yaml')
    b50 = load_config(ROOT / 'configs/experiments/e5_split_covariance_norm.yaml')
    assert config['training'] == b50['training'] and config['classifier'] == b50['classifier']
    assert config['loader'] == b50['loader']


def test_evaluate_groups_and_upper_bound():
    x, y = toy(n_classes=6)
    labels = np.array([10, 11, 12, 20, 21, 30])[y.numpy()]  # original ids, not positions
    tasks = [[10, 11, 12], [20, 21], [30]]
    sessions = evaluate(CFG, tasks, [10, 11], x, labels, x, labels, 1.0)
    assert [s['classes_seen'] for s in sessions] == [3, 5, 6]
    first, last = sessions[0], sessions[-1]
    assert first['acc_inc'] is None and first['base_to_inc'] == 0.0
    assert first['acc_seen'] == first['acc_base']
    for s in sessions[1:]:
        assert set(METRICS) <= set(s) and s['group_known'] >= s['acc_seen'] - 1e-9
        assert s['within_inc'] >= s['acc_inc'] - 1e-9
    assert set(last['per_class_accuracy']) == {10, 11, 12, 20, 21, 30}


def test_report_tables_use_fair_delta():
    sessions = lambda v: [{**{m: v for m in METRICS}, 'acc_inc': None if t == 0 else v,
                           'per_class_accuracy': {'1': v}} for t in range(2)]
    values = {'B50': 60.0, 'B50@70': 70.0, 'B20': 65.0}
    results = {'tasks': {'B20': [[1], [2]], 'B50': [[1, 3], [2]]}, 'alphas': [1.0],
               'shared_base': [1], 'class_names': ['c0', 'c1', 'c2', 'c3'],
               'runs': [{'backbone': b, 'seed': s, 'alpha': 1.0, 'sessions': sessions(v)}
                        for b, v in values.items() for s in (1, 2)]}
    assert index(results)[1] == [1, 2]
    rows = tables(results)
    delta = [r for r in rows if r['backbone'] == 'B20 - B50@70' and r['metric'] == 'acc_seen'][0]
    assert delta['T1'] == -5.0 and delta['Avg'] == -5.0 and delta['T1_std'] == 0.0
    assert {r['backbone'] for r in rows} == {b for b, _, _ in BACKBONES} | {'B20 - B50@70'}
    first = per_class_rows(results)[0]
    assert first['B20 - B50@70'] == -5.0


def test_kaggle_notebook_is_clean_and_compiles():
    notebook = json.loads((ROOT / 'notebooks/kaggle_e5b_base20.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None
