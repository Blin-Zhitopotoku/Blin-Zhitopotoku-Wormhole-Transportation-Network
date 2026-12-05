"""Reproducible, matched-budget cold/legacy/bottleneck experiments and audits."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time
from unittest.mock import patch

from npyio import read_npy, write_vector
from official_validation import OfficialEvaluator, SOURCE
import warm_start as warm
import wormhole_solver as solver


ROOT = Path(__file__).resolve().parent


def load_vector(path, problem):
    with Path(path).open('rb') as stream:
        vector, shape = read_npy(stream)
    if shape != (problem.n_ships*problem.jump_limit,):
        raise ValueError('Expected a flat decision vector.')
    values = vector.tolist()
    problem.decode(values)
    return [int(value) for value in values]


def ship_metrics(problem, network, validator, vector):
    """Audit each charged edge using ESA's own chronological multipliers."""
    report = solver.evaluate(problem, vector, network)
    validator.validate(vector, report)
    paths = report['paths']
    multipliers = validator.udp._compute_variances(paths)
    official_costs = validator.udp._accumulate_variances(paths)
    official_arrivals = validator.udp._compute_arrival_gaps(paths)[1]
    owners = defaultdict(set)
    for ship, path in enumerate(paths):
        for node in set(path):
            owners[node].add(ship)
    rows = []
    for ship, path in enumerate(paths):
        ledger = []
        for jump, (source, target) in enumerate(zip(path, path[1:])):
            edge = network.edge(source, target)
            variance = problem.variances[edge]
            multiplier = multipliers[ship, jump]
            ledger.append(dict(jump=jump+1, source=source, target=target, mean=problem.means[edge],
                               base_variance=variance, multiplier=multiplier,
                               penalized_variance=solver.f32(variance*multiplier)))
        before = sum(edge['base_variance'] for edge in ledger)
        after = sum(edge['penalized_variance'] for edge in ledger)
        validator.np.testing.assert_allclose(after, official_costs[ship], rtol=1e-12, atol=1e-12)
        validator.np.testing.assert_allclose(report['arrivals'][ship], official_arrivals[ship], rtol=0, atol=0)
        top = sorted(ledger, key=lambda edge: -edge['penalized_variance'])[:10]
        counts = Counter(path)
        shared = {node for node in path if len(owners[node]) > 1}
        rows.append(dict(ship=ship+1, variance_before_penalties=before,
                         variance_after_penalties=after, total_variance=after,
                         penalty_variance=after-before, expected_arrival=float(official_arrivals[ship]),
                         jumps=len(ledger), shared_nodes_including_destination=len(shared),
                         shared_nodes_excluding_destination=len(shared-{problem.destination}),
                         repeated_distinct_nodes=sum(count > 1 for count in counts.values()),
                         repeat_visits=sum(count-1 for count in counts.values()),
                         penalized_departures=sum(edge['multiplier'] > 1 for edge in ledger),
                         top_ten_percent=100*sum(edge['penalized_variance'] for edge in top)/after if after else 0.,
                         top_ten_base_percent=100*sum(sorted((edge['base_variance'] for edge in ledger), reverse=True)[:10])/before if before else 0.,
                         top_ten_edges=top))
    return rows


@contextmanager
def stage_timings(validator):
    timings = defaultdict(float)
    counts = defaultdict(int)
    def wrap(name, function):
        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = function(*args, **kwargs)
                if name == 'fleet_evaluation':
                    counts['complete_fleets'] += 1
                    if result['feasible']:
                        counts['feasible_fleets'] += 1
                        incumbent = counts.get('best_score', math.inf)
                        if result['fitness'][0] < incumbent:
                            counts['accepted_fleets'] += 1
                            counts['best_score'] = result['fitness'][0]
                return result
            finally:
                timings[name] += time.perf_counter()-start
        return measured
    with patch.object(solver.Network, '__init__', wrap('graph_index', solver.Network.__init__)), \
            patch.object(solver.Network, 'suffixes', wrap('suffixes', solver.Network.suffixes)), \
            patch.object(solver, '_construct', wrap('construction', solver._construct)), \
            patch.object(solver, '_improve_route', wrap('local_polish', solver._improve_route)), \
            patch.object(solver, 'evaluate', wrap('fleet_evaluation', solver.evaluate)), \
            patch.object(warm, '_improve_route', wrap('local_polish', warm._improve_route)), \
            patch.object(warm, 'reconnect_segment', wrap('reconnections', warm.reconnect_segment)), \
            patch.object(warm, 'evaluate', wrap('candidate_evaluation', warm.evaluate)), \
            patch.object(validator, 'validate', wrap('official_candidate_validation', validator.validate)):
        yield timings, counts


def paired_sign_pvalue(differences):
    """Two-sided exact sign test; ties are excluded, not counted as victories."""
    nonzero = [value for value in differences if value != 0]
    n = len(nonzero)
    if not n:
        return 1.
    tail = min(sum(value < 0 for value in nonzero), sum(value > 0 for value in nonzero))
    return min(1., 2*sum(math.comb(n, k) for k in range(tail+1))/2**n)


def experiment(database, initial_solution, output, seeds, seconds, attempts=28):
    output = Path(output)
    if output.exists():
        raise ValueError('Benchmark output must be a fresh directory.')
    if seconds <= 0 or not math.isfinite(seconds) or attempts < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Use a positive finite budget/attempt count and distinct seeds.')
    protected = {str(path.resolve()): warm.digest(path)
                 for directory in ROOT.glob('results*') if directory.is_dir()
                 for path in directory.iterdir() if path.is_file() and path.name in warm.ARTIFACTS}
    protected[str(Path(initial_solution).resolve())] = warm.digest(initial_solution)
    output.mkdir(parents=True)
    setup_start = time.perf_counter()
    problem = solver.Problem.load(database)
    network = solver.Network(problem)
    validator = OfficialEvaluator(database, problem.n_ships)
    initial = load_vector(initial_solution, problem)
    initial_report = solver.evaluate(problem, initial, network)
    validator.validate(initial, initial_report)
    fingerprints = dict(database_sha256=warm.digest(database), evaluator_sha256=warm.digest(SOURCE))
    metadata = dict(seconds_per_arm=seconds, seeds=seeds, attempts=attempts,
                    initial_solution=str(Path(initial_solution).resolve()), initial_fitness=initial_report['fitness'],
                    setup_seconds=time.perf_counter()-setup_start, python=platform.python_version(),
                    platform=platform.platform(), packages={p: importlib.metadata.version(p) for p in ('numpy', 'networkx', 'matplotlib', 'loguru')},
                    source_sha256={p: warm.digest(ROOT / p) for p in ('warm_start.py', 'wormhole_solver.py', 'routing.py', 'bottlenecks.py', 'benchmark_bottlenecks.py')},
                    protected_sha256=protected, **fingerprints)
    warm.atomic_json(output / 'metadata.json', metadata)
    warm.atomic_json(output / 'initial_ships.json', ship_metrics(problem, network, validator, initial))
    runs = []
    best_rank = warm.WarmSearch.rank(initial_report)
    best = dict(path=str(Path(initial_solution).resolve()), fitness=initial_report['fitness'])
    warm.atomic_json(output / 'best.json', best)
    try:
        for seed in seeds:
            # Rotate execution order to reduce systematic cache/thermal ordering effects.
            modes = ['cold', 'round-robin', 'bottleneck']
            shift = seed % len(modes)
            for mode in modes[shift:]+modes[:shift]:
                directory = output / f'seed-{seed:02d}' / mode
                directory.mkdir(parents=True)
                row = dict(seed=seed, mode=mode, budget_seconds=seconds, feasible=False,
                           generated=0, accepted=0, rejected=0, aborted_trial=False)
                report = None
                if mode == 'cold':
                    with stage_timings(validator) as (timings, counts):
                        start = time.perf_counter()
                        try:
                            vector, report = solver.solve(problem, restarts=1000000, attempts=attempts,
                                                           seed=seed, progress=lambda _: None, max_runtime=seconds)
                        except RuntimeError as exc:
                            row['failure'] = str(exc)
                        row['elapsed_seconds'] = time.perf_counter()-start
                    row.update(generated=counts['complete_fleets'], accepted=counts['accepted_fleets'],
                               rejected=counts['complete_fleets']-counts['accepted_fleets'])
                else:
                    search = warm.WarmSearch(problem, network, validator, initial, seed=seed, policy=mode)
                    search.state['initial_solution_path'] = str(Path(initial_solution).resolve())
                    warm.publish(directory, search.snapshot(0.), fingerprints)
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
                    with stage_timings(validator) as (timings, counts):
                        try:
                            while True:
                                poll()
                                before = search.state['chromosome']
                                search.step(poll)
                                if search.state['chromosome'] is not before:
                                    warm.publish(directory, search.snapshot(time.perf_counter()-start), fingerprints)
                        except TimeoutError:
                            row['aborted_trial'] = True
                        row['elapsed_seconds'] = time.perf_counter()-start
                    search.report = search.checked_report(search.state['chromosome'])
                    warm.publish(directory, search.snapshot(row['elapsed_seconds']), fingerprints)
                    vector, report = search.state['chromosome'], search.report
                    row.update(search.state['diagnostics'])
                    row.update(ship_selections=search.state['ship_selections'],
                               ship_acceptances=search.state['ship_acceptances'],
                               objective_ship_counts=search.state['objective_ship_counts'])
                row['stage_seconds'] = dict(timings)
                if report is not None:
                    fit = validator.validate(vector, report)
                    row.update(feasible=True, fitness=fit, objective=fit[0],
                               objective_ships=[i+1 for i, cost in enumerate(report['ship_variances']) if cost == max(report['ship_variances'])],
                               solution_path=str((directory / 'solution.npy').resolve()))
                    if mode == 'cold':
                        warm.atomic_write(directory / 'solution.npy', lambda path: write_vector(path, vector))
                        warm.atomic_json(directory / 'report.json', report)
                    warm.atomic_json(directory / 'ships.json', ship_metrics(problem, network, validator, vector))
                    if warm.WarmSearch.rank(report) < best_rank:
                        best_rank = warm.WarmSearch.rank(report)
                        best = dict(path=row['solution_path'], fitness=fit, seed=seed, mode=mode)
                        warm.atomic_json(output / 'best.json', best)
                warm.atomic_json(directory / 'diagnostics.json', row)
                runs.append(row)
                warm.atomic_json(output / 'runs.json', runs)
                print(f'Seed {seed:2d} {mode:11s}: score {row.get("objective")}; '
                      f'{row["elapsed_seconds"]:.2f}s; generated {row["generated"]}; accepted {row["accepted"]}', flush=True)
    finally:
        unchanged = all(warm.digest(path) == digest for path, digest in protected.items())
        warm.atomic_json(output / 'preservation.json', dict(all_inputs_unchanged=unchanged, sha256=protected))
        if not unchanged:
            raise RuntimeError('An existing result changed during the benchmark.')
    summary = {}
    for mode in ('cold', 'round-robin', 'bottleneck'):
        selected = [run for run in runs if run['mode'] == mode]
        scores = [run['objective'] for run in selected if run['feasible']]
        summary[mode] = dict(feasible_runs=len(scores), total_runs=len(selected),
                             best=min(scores) if scores else None, worst=max(scores) if scores else None,
                             mean=statistics.mean(scores) if scores else None,
                             median=statistics.median(scores) if scores else None,
                             stdev=statistics.stdev(scores) if len(scores) > 1 else 0.)
    differences = [next(r['objective'] for r in runs if r['seed'] == seed and r['mode'] == 'bottleneck')
                   -next(r['objective'] for r in runs if r['seed'] == seed and r['mode'] == 'round-robin') for seed in seeds]
    summary['paired_bottleneck_minus_round_robin'] = dict(differences=differences,
        mean=statistics.mean(differences), wins=sum(d < 0 for d in differences), ties=sum(d == 0 for d in differences),
        losses=sum(d > 0 for d in differences), exact_sign_test_p=paired_sign_pvalue(differences))
    warm.atomic_json(output / 'summary.json', summary)
    with (output / 'runs.csv').open('w', newline='', encoding='utf-8') as stream:
        columns = ['seed', 'mode', 'budget_seconds', 'elapsed_seconds', 'objective', 'feasible',
                   'trials', 'generated', 'accepted', 'rejected', 'arrival_rejected',
                   'individual_improvements_without_global_gain', 'accepted_primary', 'accepted_plateau']
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'database (1).npz')
    parser.add_argument('--initial-solution', type=Path, default=ROOT / 'results-warm-verified/solution.npy')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--attempts', type=int, default=28)
    args = parser.parse_args()
    experiment(args.database, args.initial_solution, args.output, args.seeds, args.seconds, args.attempts)


if __name__ == '__main__':
    main()
