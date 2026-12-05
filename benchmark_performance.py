"""Paired equal-runtime throughput/quality/memory study, using one ESA graph.

The first fixed-trial study additionally requires exact reference/optimized
trajectories. All inputs are hashed and all final worker solutions checked by
the official evaluator. Raw artifacts go to a fresh benchmark directory.
"""

import argparse
from copy import deepcopy
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time

from benchmark_bottlenecks import load_vector
from official_validation import OfficialEvaluator, SOURCE
from parallel_search import independent_seeds, run_parallel
from performance_metrics import MemorySampler, process_memory
from shared_graph import prepare_graph
from warm_start import ARTIFACTS, ROOT, WarmSearch, atomic_json, digest, publish
from wormhole_solver import Network, Problem


SOURCES = ('warm_start.py', 'wormhole_solver.py', 'lns.py', 'routing.py', 'bottlenecks.py',
           'incremental_evaluation.py', 'vector_beam.py', 'shared_graph.py', 'parallel_search.py',
           'performance_metrics.py', 'benchmark_performance.py', 'official_validation.py')


def trajectory(problem, network, validator, initial, seed, trials, backend):
    search = WarmSearch(problem, network, validator, initial, seed=seed,
                        search_mode='lns', backend=backend)
    start, cpu = time.perf_counter(), time.process_time()
    for _ in range(trials):
        search.step(lambda: None)
    elapsed, cpu = time.perf_counter()-start, time.process_time()-cpu
    search.report = search.checked_report(search.state['chromosome'])
    state = deepcopy(search.state)
    for stats in state['operator_stats'].values():
        stats.pop('seconds')
    return state, dict(backend=backend, seconds=elapsed, cpu_seconds=cpu,
                       fitness=search.report['fitness'], diagnostics=state['diagnostics'])


def experiment(database, initial_solution, output, seeds, seconds, workers, trials):
    output = Path(output)
    if output.exists():
        raise ValueError('Choose a fresh benchmark directory.')
    if (not seeds or len(set(seeds)) != len(seeds) or not math.isfinite(seconds) or seconds <= 0
            or not workers or len(set(workers)) != len(workers) or any(w < 1 for w in workers) or trials < 0):
        raise ValueError('Invalid seeds, budgets or worker counts.')
    protected = {str(path.resolve()): digest(path) for folder in ROOT.iterdir()
                 if folder.is_dir() and folder.name.startswith(('results', 'benchmark'))
                 for path in folder.rglob('*') if path.is_file() and path.name in ARTIFACTS}
    protected[str(Path(initial_solution).resolve())] = digest(initial_solution)
    output.mkdir(parents=True)
    setup_start = time.perf_counter()
    with MemorySampler() as setup_memory:
        p = Problem.load(database)
        n = Network(p)
        sparse_memory = process_memory()
        validator = OfficialEvaluator(database, p.n_ships)
        official_memory = process_memory()
        initial = load_vector(initial_solution, p)
        baseline = WarmSearch(p, n, validator, initial, search_mode='lns')
        manifest = prepare_graph(database, p, n)
    fingerprints = dict(database_sha256=digest(database), evaluator_sha256=digest(SOURCE))
    metadata = dict(python=platform.python_version(), platform=platform.platform(),
        cpu_count=__import__('os').cpu_count(), seeds=seeds, seconds=seconds, workers=workers, trials=trials,
        initial_solution=str(Path(initial_solution).resolve()), input_sha256=digest(initial_solution),
        initial_fitness=baseline.report['fitness'], setup_seconds=time.perf_counter()-setup_start,
        sparse_memory=sparse_memory, official_memory=official_memory, setup_memory_peak=setup_memory.peak,
        packages={name: importlib.metadata.version(name) for name in ('numpy', 'networkx', 'matplotlib', 'loguru')},
        source_sha256={name: digest(ROOT / name) for name in SOURCES},
        source_text={name: (ROOT / name).read_text(encoding='utf-8') for name in SOURCES},
        protected_sha256=protected, **fingerprints)
    atomic_json(output / 'metadata.json', metadata)
    rows, fixed = [], []
    best = dict(path=str(Path(initial_solution).resolve()), fitness=baseline.report['fitness'])
    best_rank = baseline.rank(baseline.report)
    try:
        if trials:
            # Paired fixed-work traces on several streams, with official checks
            # on every accepted candidate in both implementations.
            for seed in seeds[:3]:
                first, ref = trajectory(p, n, validator, initial, seed, trials, 'reference')
                second, opt = trajectory(p, n, validator, initial, seed, trials, 'optimized')
                if first != second:
                    raise AssertionError(f'Fixed-work trajectory differs for seed {seed}.')
                fixed.append(dict(seed=seed, trials=trials, identical=True, reference=ref, optimized=opt))
                atomic_json(output / 'fixed_work.json', fixed)
                print(f'Fixed work seed {seed}: exact match, {ref["seconds"]:.3f}s -> {opt["seconds"]:.3f}s', flush=True)
        arms = [('reference', 1)]+[('optimized', w) for w in workers]
        for seed_index, seed in enumerate(seeds):
            rotation = seed_index % len(arms)
            for backend, count in arms[rotation:]+arms[:rotation]:
                arm = f'{backend}-w{count}'
                folder = output / f'seed-{seed:02d}' / arm
                folder.mkdir(parents=True)
                wall = time.perf_counter()
                search = WarmSearch(p, n, validator, initial, seed=seed, search_mode='lns', backend=backend)
                search.state['initial_solution_path'] = str(Path(initial_solution).resolve())
                publish(folder, search.snapshot(0.), fingerprints)
                def save(snapshot):
                    publish(folder, snapshot, fingerprints)
                with MemorySampler() as memory:
                    parent_cpu = time.process_time()
                    if count > 1:
                        snapshot = run_parallel(search, manifest, count, independent_seeds(seed, count), seconds,
                            5., None, save, lambda _: None, memory)
                        stats = search.state['performance']
                        elapsed = stats['search_seconds']
                        diagnostics = stats['diagnostics']
                        cpu_seconds = time.process_time()-parent_cpu+stats['worker_cpu_seconds']
                    else:
                        start = time.perf_counter()
                        deadline, next_save = start+seconds, start+5.
                        def poll():
                            nonlocal next_save
                            if time.perf_counter() >= next_save:
                                save(search.snapshot(time.perf_counter()-start))
                                next_save = time.perf_counter()+5.
                            if time.perf_counter() >= deadline:
                                raise TimeoutError
                        try:
                            while True:
                                poll()
                                previous = search.state['chromosome']
                                search.step(poll)
                                if search.state['chromosome'] is not previous:
                                    save(search.snapshot(time.perf_counter()-start))
                        except TimeoutError:
                            pass
                        elapsed = time.perf_counter()-start
                        diagnostics = search.state['diagnostics']
                        cpu_seconds = time.process_time()-parent_cpu
                    search.report = search.checked_report(search.state['chromosome'])
                    if search.report['fitness'][0] > baseline.report['fitness'][0]:
                        raise RuntimeError('Benchmark attempted to worsen the baseline.')
                    save(search.snapshot(elapsed))
                useful = diagnostics['evaluated']-diagnostics['arrival_rejected']-diagnostics['path_rejected']
                row = dict(seed=seed, arm=arm, workers=count, backend=backend, search_seconds=elapsed,
                    execution_seconds=time.perf_counter()-wall, cpu_seconds=cpu_seconds,
                    worker_seeds=independent_seeds(seed, count), memory_peak=memory.peak,
                    memory_by_pid=memory.by_pid, diagnostics=diagnostics,
                    trials_per_second=diagnostics['trials']/elapsed,
                    candidates_per_second=diagnostics['evaluated']/elapsed,
                    feasible_candidates=useful, feasible_per_second=useful/elapsed,
                    fitness=search.report['fitness'], official_validated=search.report['official_validated'],
                    solution_path=str((folder / 'solution.npy').resolve()))
                atomic_json(folder / 'experiment.json', row)
                rows.append(row)
                atomic_json(output / 'runs.json', rows)
                if search.rank(search.report) < best_rank:
                    best_rank = search.rank(search.report)
                    best = dict(path=row['solution_path'], fitness=row['fitness'], seed=seed, arm=arm)
                atomic_json(output / 'best.json', best)
                print(f'{seed=} {arm}: J={row["fitness"][0]:.9f}, eval/s={row["candidates_per_second"]:.3f}, '
                      f'feasible/s={row["feasible_per_second"]:.3f}, private={memory.peak.get("private_bytes", 0)/2**20:.1f} MiB', flush=True)
        summary = {}
        for arm in sorted({row['arm'] for row in rows}):
            group = [row for row in rows if row['arm'] == arm]
            summary[arm] = dict(runs=len(group), mean_objective=statistics.mean(row['fitness'][0] for row in group),
                best_objective=min(row['fitness'][0] for row in group),
                mean_evaluations_per_second=statistics.mean(row['candidates_per_second'] for row in group),
                mean_feasible_per_second=statistics.mean(row['feasible_per_second'] for row in group),
                mean_trials_per_second=statistics.mean(row['trials_per_second'] for row in group),
                mean_execution_seconds=statistics.mean(row['execution_seconds'] for row in group),
                mean_cpu_seconds=statistics.mean(row['cpu_seconds'] for row in group),
                max_tree_private_bytes=max(row['memory_peak'].get('private_bytes', 0) for row in group),
                max_tree_rss_bytes=max(row['memory_peak'].get('rss_bytes', 0) for row in group))
        atomic_json(output / 'summary.json', dict(arms=summary, best=best, fixed_work=fixed))
    finally:
        unchanged = all(digest(path) == value for path, value in protected.items())
        atomic_json(output / 'preservation.json', dict(all_inputs_unchanged=unchanged, sha256=protected))
        if not unchanged:
            raise RuntimeError('A protected input changed during the experiment.')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=Path('database (1).npz'))
    parser.add_argument('--initial-solution', type=Path, default=Path('results-lns-best/solution.npy'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4])
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--trials', type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(experiment(args.database, args.initial_solution, args.output,
                               args.seeds, args.seconds, args.workers, args.trials), indent=2))


if __name__ == '__main__':
    main()
