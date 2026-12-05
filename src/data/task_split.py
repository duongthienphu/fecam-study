"""Deterministic class-incremental splits; labels are positions in class_order."""

import numpy as np


class TaskSplit:
    def __init__(self, total_classes=100, initial_classes=50, increment=10,
                 class_order_seed=1993, skip_classes=0):
        """skip_classes drops that many classes of the order right after the base task,
        e.g. initial 20 + skip 30 keeps the B50 protocol's incremental tasks unchanged."""
        if (not 1 <= initial_classes <= total_classes <= 100 or increment <= 0 or skip_classes < 0
                or (total_classes - initial_classes - skip_classes) % increment
                or initial_classes + skip_classes > total_classes):
            raise ValueError('Require 1 <= initial <= total <= 100 and equal increments')
        # PyCIL uses the legacy MT19937 permutation, not default_rng.
        order = np.random.RandomState(class_order_seed).permutation(100).tolist()
        self.class_order = (order[:initial_classes]
                            + order[initial_classes + skip_classes:total_classes])
        total_classes = len(self.class_order)
        self.label_map = {original: mapped for mapped, original in enumerate(self.class_order)}
        self.tasks = [list(range(initial_classes))]
        self.tasks += [list(range(start, start + increment))
                       for start in range(initial_classes, total_classes, increment)]

    def remap(self, labels):
        try:
            return [self.label_map[int(label)] for label in labels]
        except KeyError as exc:
            raise ValueError(f'Class not in this protocol: {exc.args[0]}') from exc

    def classes(self, task, seen=False):
        if not 0 <= task < len(self.tasks):
            raise ValueError(f'Invalid task {task}; expected 0..{len(self.tasks) - 1}')
        return list(range(self.tasks[task][-1] + 1)) if seen else self.tasks[task]

    def indices(self, labels, task, seen=False):
        allowed = {self.class_order[i] for i in self.classes(task, seen)}
        return [i for i, label in enumerate(labels) if int(label) in allowed]
