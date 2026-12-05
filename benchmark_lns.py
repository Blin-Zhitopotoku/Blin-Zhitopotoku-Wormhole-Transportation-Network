"""Equal-time benchmark of adaptive LNS against the previous bottleneck search."""

import argparse
from collections import defaultdict
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time

from benchmark_bottlenecks import load_vector, paired_sign_pvalue, ship_metrics
from lns import OPERATORS, DEFAULT_OPERATORS
from official_validation import OfficialEvaluator, SOURCE
import warm_start as warm
from wormhole_solver import Problem, Network


ROOT = Path(__file__).resolve().parent


def experiment(database, initial_solution, output, seeds, seconds, modes, operators=None):
    output = Path(output)
    if output.exists():
        raise ValueError('Choose a fresh benchmark output directory.')
    if (not seeds or len(seeds) != len(set(seeds)) or not math.isfinite(seconds) or seconds <= 0
            or not modes or len(modes) != len(set(modes))
            or any(mode not in ('previous', 'lns', 'lns-all', 'arrival-local', 'arrival-lns')
                   and not mode.startswith('window@') for mode in modes)):
        raise ValueError('Invalid seeds, budget or benchmark arms.')
    selected_operators = list(DEFAULT_OPERATORS if operators is None else operators)
    if not selected_operators or any(name not in OPERATORS for name in selected_operators):
        raise ValueError('Invalid operators.')
    protected = {}
    for directory in ROOT.iterdir():
        if directory.is_dir() and directory.name.startswith(('results', 'benchmark')):
            for path in directory.rglob('*'):
                if path.is_file() and path.name in warm.ARTIFACTS:
                    protected[str(path.resolve())] = warm.digest(path)
    protected[str(Path(initial_solution).resolve())] = warm.digest(initial_solution)
    output.mkdir(parents=True)
    started = time.perf_counter()
    problem = Problem.load(database)
    network = Network(problem)
    validator = OfficialEvaluator(database, problem.n_ships)
    initial = load_vector(initial_solution, problem)
    baseline = warm.WarmSearch(problem, network, validator, initial, policy='bottleneck')
    fingerprints = dict(database_sha256=warm.digest(database), evaluator_sha256=warm.digest(SOURCE))
    source_files = ('lns.py', 'warm_start.py', 'wormhole_solver.py', 'routing.py',
                    'bottlenecks.py', 'benchmark_lns.py')
    metadata = dict(seeds=seeds, seconds=seconds, modes=modes, operators=selected_operators,
        initial_solution=str(Path(initial_solution).resolve()), initial_fitness=baseline.report['fitness'],
        setup_seconds=time.perf_counter()-started, python=platform.python_version(), platform=platform.platform(),
        packages={p: importlib.metadata.version(p) for p in ('numpy', 'networkx', 'matplotlib', 'loguru')},
        source_sha256={p: warm.digest(ROOT / p) for p in source_files},
        source_text={p: (ROOT / p).read_text(encoding='utf-8') for p in source_files},
        protected_sha256=protected, **fingerprints)
    warm.atomic_json(output / 'metadata.json', metadata)
    warm.atomic_json(output / 'initial_ships.json', ship_metrics(problem, network, validator, initial))
    best = dict(path=str(Path(initial_solution).resolve()), fitness=baseline.report['fitness'])
    best_rank = baseline.rank(baseline.report)
    warm.atomic_json(output / 'best.json', best)
    runs = []
    try:
        for seed in seeds:
            rotation = seed % len(modes)
            for mode in modes[rotation:]+modes[:rotation]:
                directory = output / f'seed-{seed:02d}' / mode
                directory.mkdir(parents=True)
                chosen = list(OPERATORS) if mode == 'lns-all' else selected_operators
                local = mode in ('previous', 'arrival-local')
                adaptive = mode.startswith(('arrival-', 'window@'))
                search = warm.WarmSearch(problem, network, validator, initial, seed=seed, policy='bottleneck',
                    search_mode='local' if local else 'lns', operators=None if local else chosen,
                    arrival_strategy='adaptive' if adaptive else 'off',
                    arrival_centre=float(mode.split('@')[1]) if mode.startswith('window@') else None)
                search.state['initial_solution_path'] = str(Path(initial_solution).resolve())
                warm.publish(directory, search.snapshot(0.), fingerprints)
                timeline = [dict(seconds=0., objective=search.report['fitness'][0])]
                start = time.perf_counter()
                deadline, next_save = start+seconds, start+5.
                def poll():
                    nonlocal next_save
                    now = time.perf_counter()
                    if now >= next_save:
                        warm.publish(directory, search.snapshot(now-start), fingerprints)
                        next_save = time.perf_counter()+5.
                    if time.perf_counter() >= deadline:
                        raise TimeoutError
                try:
                    while True:
                        poll()
                        before = search.state['chromosome']
                        if mode.startswith('window@'):
                            from lns import step
                            step(search, poll, arrival_only=True)
                        else:
                            search.step(poll)
                        if search.state['chromosome'] is not before:
                            elapsed = time.perf_counter()-start
                            timeline.append(dict(seconds=elapsed, objective=search.report['fitness'][0]))
                            warm.publish(directory, search.snapshot(elapsed), fingerprints)
                            if search.rank(search.report) < best_rank:
                                best_rank = search.rank(search.report)
                                best = dict(path=str((directory / 'solution.npy').resolve()),
                                            fitness=search.report['fitness'], seed=seed, mode=mode)
                                warm.atomic_json(output / 'best.json', best)
                except TimeoutError:
                    pass
                elapsed = time.perf_counter()-start
                search.report = search.checked_report(search.state['chromosome'])
                warm.publish(directory, search.snapshot(elapsed), fingerprints)
                row = dict(seed=seed, mode=mode, elapsed_seconds=elapsed,
                    objective=search.report['fitness'][0], fitness=search.report['fitness'],
                    iterations=search.state['iterations'], diagnostics=search.state['diagnostics'],
                    timeline=timeline, solution_path=str((directory / 'solution.npy').resolve()),
                    operator_stats=search.state.get('operator_stats', {}),
                    arrival_search=search.snapshot(elapsed)['report'].get('arrival_search'),
                    arrival_work_seconds=search.snapshot(elapsed)['report'].get('arrival_work_seconds'),
                    official_validated=search.report['official_validated'],
                    ship_selections=search.state['ship_selections'])
                warm.atomic_json(directory / 'ships.json', ship_metrics(problem, network, validator, search.state['chromosome']))
                warm.atomic_json(directory / 'experiment.json', row)
                runs.append(row)
                warm.atomic_json(output / 'runs.json', runs)
                print(f'Seed {seed:2d} {mode:8s}: {row["objective"]:.12f}; {elapsed:.2f}s; '
                      f'{row["iterations"]} trials; {row["diagnostics"]["accepted"]} accepted', flush=True)
                for name, stat in row['operator_stats'].items():
                    if stat['calls'] or stat['timeouts']:
                        print(f'  {name:12s} calls={stat["calls"]} feasible={stat["feasible"]} '
                              f'accepted={stat["accepted"]} gain={stat["objective_gain"]:.6f} '
                              f'seconds={stat["seconds"]:.3f}', flush=True)
    finally:
        unchanged = all(warm.digest(path) == value for path, value in protected.items())
        warm.atomic_json(output / 'preservation.json', dict(all_inputs_unchanged=unchanged, sha256=protected))
        if not unchanged:
            raise RuntimeError('An existing input artifact changed during the benchmark.')
    summary = {}
    for mode in modes:
        group = [row for row in runs if row['mode'] == mode]
        scores = [row['objective'] for row in group]
        aggregate = defaultdict(float)
        by_operator = {name: defaultdict(float) for name in OPERATORS}
        for row in group:
            for key, value in row['diagnostics'].items():
                aggregate[key] += value
            for name, stats in row['operator_stats'].items():
                for key, value in stats.items():
                    by_operator.setdefault(name, defaultdict(float))[key] += value
        summary[mode] = dict(mean=statistics.mean(scores), median=statistics.median(scores),
            best=min(scores), worst=max(scores), stdev=statistics.stdev(scores) if len(scores)>1 else 0.,
            diagnostics=dict(aggregate), operators={name: dict(stats) for name, stats in by_operator.items()})
    if 'previous' in modes:
        for mode in modes:
            if mode == 'previous':
                continue
            differences = [next(r['objective'] for r in runs if r['seed']==seed and r['mode']==mode)
                -next(r['objective'] for r in runs if r['seed']==seed and r['mode']=='previous') for seed in seeds]
            summary[f'{mode}_minus_previous'] = dict(differences=differences,
                mean=statistics.mean(differences), wins=sum(d<0 for d in differences),
                ties=sum(d==0 for d in differences), losses=sum(d>0 for d in differences),
                exact_sign_p=paired_sign_pvalue(differences))
    warm.atomic_json(output / 'summary.json', summary)
    with (output / 'runs.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('seed', 'mode', 'seconds', 'objective', 'trials', 'generated', 'accepted', 'arrival_rejected'))
        for row in runs:
            d=row['diagnostics']
            writer.writerow((row['seed'],row['mode'],row['elapsed_seconds'],row['objective'],row['iterations'],
                             d['generated'],d['accepted'],d['arrival_rejected']))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT/'database (1).npz')
    parser.add_argument('--initial-solution', type=Path, default=ROOT/'results/solution.npy')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(10)))
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--modes', nargs='+', choices=('previous','lns','lns-all','arrival-local','arrival-lns'), default=['previous','lns'])
    parser.add_argument('--window-centres', nargs='+', type=float, help='Additional window-only diagnostic arms, each with the same runtime budget.')
    parser.add_argument('--operators', nargs='+', choices=OPERATORS)
    args=parser.parse_args()
    if args.window_centres:
        args.modes += [f'window@{centre}' for centre in args.window_centres]
    experiment(args.database,args.initial_solution,args.output,args.seeds,args.seconds,args.modes,args.operators)


if __name__=='__main__':
    main()
