import json
import io
from contextlib import redirect_stdout
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import yaml

ROOT = Path(__file__).resolve().parents[1]


class BackboneNotebookTests(unittest.TestCase):
    def test_three_seeds_keep_recipe_and_reject_shortened_training(self):
        notebook = json.loads((ROOT / 'notebooks/backbone.ipynb').read_text(encoding='utf-8'))
        code = next(''.join(c['source']) for c in notebook['cells'] if c['id'] == 'config')
        validation = code.split('split = TaskSplit', 1)[0]
        recipe = yaml.safe_load((ROOT / 'configs/reproduction/cifar100_fecam.yaml').read_text())
        orders = []
        for seed in (1, 2, 3):
            ns = dict(load_config=Mock(return_value=deepcopy(recipe)), REPO_DIR=ROOT, SEED=seed)
            exec(validation, ns)
            self.assertEqual(ns['config']['seed'], seed)
            self.assertNotIn('classifier', ns['config'])
            orders.append(ns['config']['split'])
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(orders[1], orders[2])
        recipe['training']['epochs'] = 1
        with self.assertRaises(ValueError):
            exec(validation, dict(load_config=Mock(return_value=recipe), REPO_DIR=ROOT, SEED=1))

    def test_training_cell_only_trains_base_and_writes_handoff(self):
        notebook = json.loads((ROOT / 'notebooks/backbone.ipynb').read_text(encoding='utf-8'))
        cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        self.assertIn('train', cells)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config = {'seed': 2, 'split': {'initial_classes': 50},
                      'training': {'epochs': 200}, 'dataset': {'root': 'data'}}
            records = [{'epoch': i, 'loss': 1.0} for i in range(1, 201)]
            def train(model, loader, **kwargs):
                for record in records:
                    kwargs['on_epoch'](record)
                return records
            def save(path, model, metadata):
                path.write_bytes(b'checkpoint')
                self.assertEqual(metadata['epochs_completed'], 200)
                self.assertEqual(metadata['config'], config)
            split = SimpleNamespace(class_order=list(range(100)))
            data = {'train': SimpleNamespace(_fingerprint='train'),
                    'test': SimpleNamespace(_fingerprint='test')}
            loader = SimpleNamespace(dataset=range(25000))
            ns = dict(config=config, RUN_DIR=output, REPO_DIR=ROOT, DEVICE='cpu',
                      manifest={'provenance': {}}, split=split, json=json, Path=Path,
                      seed_everything=Mock(), load_cifar100=Mock(return_value=data),
                      make_loader=Mock(return_value=loader), Backbone=Mock(),
                      train_base=Mock(side_effect=train), save_checkpoint=Mock(side_effect=save))
            with redirect_stdout(io.StringIO()):
                exec(compile(cells['train'], '<notebook train>', 'exec'), ns)
            ns['train_base'].assert_called_once()
            ns['seed_everything'].assert_called_once_with(2)
            ns['make_loader'].assert_called_once_with(data, split, config, 0, 'train', 'cpu', augment=True)
            self.assertEqual(ns['Backbone'].call_args.args, (50,))
            self.assertEqual(len((output / 'epochs.jsonl').read_text().splitlines()), 200)
            self.assertEqual(json.loads((output / 'summary.json').read_text())['status'], 'completed')
            self.assertTrue((output / 'base.pt').is_file())

    def test_cells_are_clean_python(self):
        notebook = json.loads((ROOT / 'notebooks/backbone.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook>', 'exec')
                self.assertEqual(cell.get('outputs'), [])
                self.assertIsNone(cell.get('execution_count'))


if __name__ == '__main__':
    unittest.main()
