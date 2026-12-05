"""Profile fixed-trial optimizer work and process memory without changing search."""

import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import time

from benchmark_bottlenecks import load_vector
from official_validation import OfficialEvaluator
from performance_metrics import MemorySampler, process_memory
from warm_start import WarmSearch, atomic_json, digest
from wormhole_solver import Problem, Network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=Path('database (1).npz'))
    parser.add_argument('--initial-solution', type=Path, default=Path('results-lns-best/solution.npy'))
    parser.add_argument('--backend', choices=('reference', 'python', 'optimized'), default='optimized')
    parser.add_argument('--trials', type=int, default=150)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    with MemorySampler() as memory:
        start = time.perf_counter()
        p = Problem.load(args.database)
        n = Network(p)
        sparse_memory = process_memory()
        sparse_seconds = time.perf_counter()-start
        v = OfficialEvaluator(args.database, p.n_ships)
        official_memory = process_memory()
        x = load_vector(args.initial_solution, p)
        search = WarmSearch(p, n, v, x, seed=args.seed, policy='bottleneck', search_mode='lns', backend=args.backend)
        # Stop the sampler while cProfile runs: sampling/ctypes/thread hooks
        # must not be mistaken for optimizer CPU hotspots.
        memory.__exit__(None, None, None)
        profile = cProfile.Profile()
        start = time.perf_counter()
        profile.enable()
        for _ in range(args.trials):
            search.step(lambda: None)
        profile.disable()
        elapsed = time.perf_counter()-start
        search.checked_report(search.state['chromosome'])
        text = io.StringIO()
        pstats.Stats(profile, stream=text).strip_dirs().sort_stats('cumulative').print_stats(35)
        profile.dump_stats(str(args.output/'cpu.pstats'))
        (args.output/'cpu.txt').write_text(text.getvalue(), encoding='utf-8')
    result = dict(trials=args.trials, seed=args.seed, backend=args.backend, seconds=elapsed,
                  diagnostics=search.state['diagnostics'], fitness=search.report['fitness'],
                  sparse_load_seconds=sparse_seconds, sparse_memory=sparse_memory,
                  official_memory=official_memory, memory_peak=memory.peak,
                  memory_sampling_paused_during_cpu_profile=True,
                  source_sha256={name: digest(Path(__file__).with_name(name)) for name in
                      ('warm_start.py', 'lns.py', 'wormhole_solver.py', 'incremental_evaluation.py', 'vector_beam.py')},
                  input_sha256=digest(args.initial_solution), database_sha256=digest(args.database))
    atomic_json(args.output/'profile.json', result)
    print(json.dumps(result, indent=2))
    print(text.getvalue())


if __name__ == '__main__':
    main()
