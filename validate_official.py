"""Cross-check a saved solution against the evaluator originally supplied by ESA."""

import argparse
from pathlib import Path

import numpy as np

from wormhole_solver import Problem, evaluate
from official_validation import OfficialEvaluator


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solution', nargs='?', type=Path, default=Path('results/solution.npy'))
    parser.add_argument('--database', type=Path, default=root / 'database (1).npz')
    args = parser.parse_args()
    x = np.load(args.solution, allow_pickle=False)
    problem = Problem.load(args.database)
    report = evaluate(problem, x.tolist())
    expected = OfficialEvaluator(args.database, problem.n_ships).validate(x, report)
    print(f'Official evaluator agrees; feasible. Fitness vector: {expected}')


if __name__ == '__main__':
    main()
