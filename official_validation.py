"""Load the supplied ESA evaluator without changing its evaluation methods."""

import ast
from functools import lru_cache
from pathlib import Path


SOURCE = next(Path(__file__).resolve().parent.glob('spoc-2-*.py.txt'))


@lru_cache(maxsize=1)
def evaluator_type():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    tree.body = [statement for statement in tree.body if not (
        isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'udp' for target in statement.targets))]
    namespace = {}
    exec(compile(tree, str(SOURCE), 'exec'), namespace)
    return namespace['wormhole_traversal_udp']


class OfficialEvaluator:
    is_official = True

    def __init__(self, database, n_ships=12):
        try:
            import numpy as np
            self.udp = evaluator_type()(database=database, n_ships=n_ships)
        except ImportError as exc:
            raise RuntimeError('Official validation requires requirements-validation.txt.') from exc
        self.np = np

    def validate(self, chromosome, report):
        """Require feasible, finite fitness and agreement with the local evaluator."""
        expected = self.udp.fitness(self.np.asarray(chromosome, dtype=self.np.int32))
        if (not all(self.np.isfinite(expected)) or expected[1] != 0
                or expected[2] != 0 or expected[3] > 0):
            raise ValueError(f'Official evaluator rejected solution: {expected}')
        self.np.testing.assert_allclose(report['fitness'], expected, rtol=1e-12, atol=1e-8)
        if not report['feasible']:
            raise ValueError('Standalone evaluator rejected the officially feasible solution.')
        return [float(value) for value in expected]
