import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def notebook_cells():
    doc = json.loads((ROOT / 'notebooks/original_code.ipynb').read_text(encoding='utf-8'))
    return {c['id']: ''.join(c['source']) for c in doc['cells'] if c['cell_type'] == 'code'}


class OriginalNotebookTests(unittest.TestCase):
    def test_original_training_is_called_once_then_weights_are_reloaded(self):
        namespace = {}
        exec(notebook_cells()['runner-source'], namespace)
        tree = ast.parse(namespace['RUNNER_SOURCE'])
        selected = [node for node in tree.body if
                    isinstance(node, ast.FunctionDef) and node.name == 'state_hash'
                    or isinstance(node, ast.ClassDef) and node.name == 'SharedBackboneFeCAM']
        calls = []

        class FakeOriginal:
            def _train_function(self, *args):
                calls.append('train')
                with torch.no_grad():
                    self._network.convnet.weight.fill_(3)

        import hashlib
        import logging
        namespace.update(FeCAM=FakeOriginal, torch=torch, hashlib=hashlib, logging=logging)
        exec(compile(ast.Module(body=selected, type_ignores=[]), '<adapter>', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as directory:
            hashes = []
            for variant in ('classwise', 'ncm', 'shared'):
                model = namespace['SharedBackboneFeCAM']()
                model._network = torch.nn.Module()
                model._network.convnet = torch.nn.Linear(2, 2)
                model._cur_task = 0
                model.variant = variant
                model.checkpoint = Path(directory) / 'base.pt'
                model.recipe = {'training_seed': 1}
                model.data_manager = SimpleNamespace(_class_order=[2, 1])
                model.args = {'init_epochs': 200}
                model._train_function(None, None, None, None)
                self.assertTrue(torch.all(model._network.convnet.weight == 3))
                hashes.append(model.base_hash)
            self.assertEqual(calls, ['train'])
            self.assertEqual(len(set(hashes)), 1)
            model.recipe = {'training_seed': 2}
            with self.assertRaises(ValueError):
                model._train_function(None, None, None, None)

    def test_notebook_and_embedded_runner_compile(self):
        cells = notebook_cells()
        for source in cells.values():
            compile(source, '<notebook>', 'exec')
        namespace = {}
        exec(cells['runner-source'], namespace)
        compile(namespace['RUNNER_SOURCE'], '<original runner>', 'exec')

    def test_classifier_variants_preserve_training_recipe(self):
        namespace = {}
        exec(notebook_cells()['runner-source'], namespace)
        tree = ast.parse(namespace['RUNNER_SOURCE'])
        imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                   and not (isinstance(node, ast.ImportFrom) and node.module.startswith(('models', 'utils', 'trainer')))]
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'variant_config']
        exec(compile(ast.Module(body=imports + functions, type_ignores=[]), '<variants>', 'exec'), namespace)
        base = dict(init_weight_decay=0.0001, seed=[1993], init_epochs=200,
                    full_cov=True, per_class=True, ncm=False, tukey=True)
        variants = [namespace['variant_config'](base, name) for name in ('classwise', 'ncm', 'shared')]
        self.assertEqual(base['ncm'], False)
        self.assertTrue(variants[1]['ncm'])
        self.assertFalse(variants[1]['tukey'])
        self.assertFalse(variants[2]['per_class'])
        for config in variants:
            self.assertEqual(config['seed'], [1993])
            self.assertEqual(config['init_epochs'], 200)
            self.assertEqual(config['init_weight_decay'], 0.0001)
            self.assertTrue(config['full_cov'])


if __name__ == '__main__':
    unittest.main()
