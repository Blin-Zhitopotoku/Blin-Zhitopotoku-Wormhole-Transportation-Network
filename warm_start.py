"""Incumbent route optimization with verified, atomic, resumable checkpoints."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

from bottlenecks import POLICIES, bottleneck_ships, empty_diagnostics, select_ship
from npyio import read_npy, write_vector
from official_validation import OfficialEvaluator, SOURCE
from routing import _improve_route, reconnect_segment
from wormhole_solver import Network, Problem, evaluate


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ('solution.npy', 'submission.json', 'report.json', 'checkpoint.json')
CHECKPOINT_VERSION = 1


def digest(filename):
    with Path(filename).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def same_path(first, second):
    a, b = Path(first), Path(second)
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def check_output_directory(output, initial_solution=None, resume=None):
    """Allow guarded results updates; protect inputs and unrelated experiments."""
    output = Path(output)
    permanent = output.resolve().name == 'results'
    continuing = resume is not None and same_path(resume, output / 'checkpoint.json')
    for name in ARTIFACTS:
        target = output / name
        if initial_solution is not None and same_path(target, initial_solution) and not (
                permanent and target.resolve() == Path(initial_solution).resolve()):
            raise ValueError('Output would overwrite the initial solution; choose another --output directory.')
        for baseline_name in ARTIFACTS:
            if not same_path(output, ROOT / 'results') and same_path(target, ROOT / 'results' / baseline_name):
                raise ValueError('An output file aliases the permanent results.')
        if target.exists() and not continuing and not permanent:
            raise ValueError(f'{target} already exists; use --resume or choose a new output directory.')


@contextmanager
def output_lock(output):
    """An OS lock is released on process death, so a killed run can resume."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.optimizer.lock').open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another optimizer is using {output}.') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def atomic_write(path, writer):
    """Flush a sibling temporary file, then replace exactly one complete file."""
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        writer(temporary)
        with temporary.open('r+b') as stream:
            os.fsync(stream.fileno())
        for attempt in range(7):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                # Windows indexers/antivirus can briefly hold the destination.
                # Retry only access/sharing/lock errors; never truncate a target.
                if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 6:
                    raise
                time.sleep(min(.005*2**attempt, .1))
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    atomic_write(path, lambda temporary: temporary.write_text(payload, encoding='utf-8'))


def read_checkpoint(path):
    state = json.loads(Path(path).read_text(encoding='utf-8'))
    required = {'version', 'database_sha256', 'evaluator_sha256', 'chromosome',
                'rng_state', 'iterations', 'seed', 'initial_score',
                'elapsed_search_seconds', 'initial_solution_path'}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError('Incomplete or malformed checkpoint.')
    if not isinstance(state['initial_solution_path'], str):
        raise ValueError('Invalid protected initial solution path.')
    return state


def tuple_state(value):
    return tuple(tuple_state(item) for item in value) if isinstance(value, list) else value


class WarmSearch:
    """Track a verified best fleet and, optionally, a separate exploratory walk."""

    def __init__(self, problem, network, validator, chromosome, seed=42, state=None, policy=None,
                 search_mode=None, operators=None, backend="optimized", acceptance=None, annealing=None):
        if backend not in ("reference", "optimized", "python"):
            raise ValueError("Invalid performance backend.")
        self.backend = backend
        self.problem, self.network, self.validator = problem, network, validator
        report = self.checked_report(chromosome)
        self.loaded_score = report['fitness'][0]
        if state is None:
            state = dict(chromosome=list(chromosome), iterations=0, seed=seed,
                         initial_score=self.loaded_score,
                         rng_state=random.Random(seed).getstate(), elapsed_search_seconds=0.)
        if (type(state['iterations']) is not int or state['iterations'] < 0
                or not math.isfinite(state['initial_score']) or state['initial_score'] < self.loaded_score
                or not math.isfinite(state['elapsed_search_seconds']) or state['elapsed_search_seconds'] < 0):
            raise ValueError('Invalid checkpoint counters or baseline score.')
        rng = random.Random()
        rng.setstate(tuple_state(state['rng_state']))
        self.state, self.report = dict(state), report
        self.state['acceptance'] = acceptance or state.get('acceptance', 'greedy')
        if self.state['acceptance'] not in ('greedy', 'annealing', 'greedy-expanded'):
            raise ValueError('Invalid acceptance policy.')
        # Legacy checkpoints retain their old trial sequence unless migration is
        # explicitly requested. New searches use the bottleneck policy.
        self.state['ship_policy'] = policy or state.get('ship_policy', 'round-robin' if 'report' in state else 'bottleneck')
        if self.state['ship_policy'] not in POLICIES:
            raise ValueError('Invalid checkpoint ship policy.')
        self.state.setdefault('ship_selections', [0]*problem.n_ships)
        self.state.setdefault('ship_acceptances', [0]*problem.n_ships)
        self.state.setdefault('objective_ship_counts', [0]*problem.n_ships)
        self.state.setdefault('diagnostics', empty_diagnostics())
        for key in ('ship_selections', 'ship_acceptances', 'objective_ship_counts'):
            values = self.state[key]
            if len(values) != problem.n_ships or any(type(v) is not int or v < 0 for v in values):
                raise ValueError(f'Invalid checkpoint {key}.')
        if any(type(v) is not int or v < 0 for v in self.state['diagnostics'].values()):
            raise ValueError('Invalid checkpoint diagnostics.')
        self.state['search_mode'] = search_mode or state.get('search_mode',
            'lns' if self.state['acceptance'] != 'greedy' else 'local')
        if self.state['search_mode'] not in ('local', 'lns'):
            raise ValueError('Invalid search mode.')
        if operators is not None and self.state['search_mode'] != 'lns':
            raise ValueError('Operator selection requires LNS mode.')
        if self.state['acceptance'] != 'greedy' and self.state['search_mode'] != 'lns':
            raise ValueError('Annealing requires --search-mode lns.')
        if annealing and self.state['acceptance'] == 'greedy':
            raise ValueError('Temperature options require --acceptance annealing.')
        if self.state['acceptance'] != 'greedy':
            from lns import annealing_state, energy, temperature
            walk = self.state.get('annealing')
            if walk is None:
                walk = annealing_state(self.loaded_score, chromosome, annealing)
            else:
                walk = dict(walk)
                try:
                    config = dict(walk['config'], **(annealing or {}))
                    walk['config'] = annealing_state(self.loaded_score, chromosome, config)['config']
                    if annealing and 'initial_temperature' in annealing:
                        walk['base_temperature'], walk['cycle_steps'] = config['initial_temperature'], 0
                    if annealing and 'violation_penalty' in annealing:
                        walk['penalty'] = config['violation_penalty']
                    integers = ('energy_steps', 'cycle_steps', 'stagnation', 'reheats', 'resets',
                                'calibrations', 'current_moves', 'uphill_moves', 'infeasible_moves', 'feasible_moves', 'worse_objective_moves')
                    if (any(type(walk[k]) is not int or walk[k] < 0 for k in integers)
                            or any(not math.isfinite(walk[k]) or walk[k] <= 0 for k in ('base_temperature', 'temperature', 'penalty'))
                            or any(not math.isfinite(walk[k]) or walk[k] < 0 for k in ('max_excursion', 'max_violation'))
                            or len(walk['samples']) > 64 or any(not math.isfinite(x) or x <= 0 for x in walk['samples'])
                            or any(len(walk[k]) > 4096 or any(not isinstance(x, str) or len(x) != 64 for x in walk[k]) for k in ('hashes', 'feasible_hashes'))):
                        raise ValueError('Invalid annealing counters.')
                    current = evaluate(problem, walk['current_chromosome'], network)
                    if not math.isfinite(energy(current, walk, problem.window)):
                        raise ValueError('Invalid annealing current solution.')
                    if current['feasible'] and self.rank(current) < self.rank(report):
                        raise ValueError('Annealing checkpoint lost its best feasible solution.')
                    self._annealing_report = current
                    walk['temperature'] = temperature(walk)
                except (KeyError, TypeError, OverflowError) as exc:
                    raise ValueError('Malformed annealing checkpoint.') from exc
            self.state['annealing'] = walk
        if self.state['search_mode'] == 'lns':
            from lns import OPERATORS, DEFAULT_OPERATORS, empty_operator_stats
            selected = list(operators if operators is not None else state.get('lns_operators', DEFAULT_OPERATORS))
            if not selected or len(selected) != len(set(selected)) or any(name not in OPERATORS for name in selected):
                raise ValueError('Invalid LNS operator list.')
            self.state['lns_operators'] = selected
            self.state.setdefault('operator_stats', {name: empty_operator_stats() for name in OPERATORS})
            for name in OPERATORS:
                self.state['operator_stats'].setdefault(name, empty_operator_stats())
                record = self.state['operator_stats'][name]
                if not isinstance(record, dict) or set(record) != set(empty_operator_stats()):
                    raise ValueError('Invalid operator statistics.')
                for key, value in record.items():
                    if key in ('seconds', 'objective_gain', 'reward'):
                        valid = isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                    else:
                        valid = type(value) is int and value >= 0
                    if not valid:
                        raise ValueError('Invalid operator statistics value.')

    def checked_report(self, chromosome):
        report = evaluate(self.problem, chromosome, self.network)
        fitness = self.validator.validate(chromosome, report)
        report.update(fitness=fitness, official_validated=getattr(self.validator, "is_official", True))
        if report["official_validated"]:
            report["official_fitness"] = fitness
        return report

    def candidate_report(self, paths):
        if self.backend == "reference":
            return evaluate(self.problem, self.problem.encode(paths), self.network)
        from incremental_evaluation import FleetEvaluator
        if not hasattr(self, "_fleet_evaluator"):
            self._fleet_evaluator = FleetEvaluator(self.problem, self.network)
        return self._fleet_evaluator.evaluate(paths, self.report)

    @staticmethod
    def rank(report):
        # Improve secondary bottlenecks on a minimax plateau, without accepting
        # an increase in the official primary objective.
        return (report['fitness'][0], *sorted(report['ship_variances'], reverse=True))

    def step(self, poll):
        if self.state['search_mode'] == 'lns':
            from lns import step
            return step(self, poll)
        p = self.problem
        rng = random.Random()
        rng.setstate(tuple_state(self.state['rng_state']))
        iteration = self.state['iterations']
        selections = self.state['ship_selections'].copy()
        policy = self.state['ship_policy']
        ship = select_ship(self.report['ship_variances'], selections, iteration, policy)
        paths = self.report['paths']
        blocked = [False] * (p.n_nodes+1)
        for other, path in enumerate(paths):
            if other != ship:
                for node in path[:-1]:
                    blocked[node] = True
        others = [arrival for i, arrival in enumerate(self.report['arrivals']) if i != ship]
        lower = max(others)-p.window if others else -math.inf
        upper = min(others)+p.window if others else math.inf
        poll()
        polish = (iteration < p.n_ships if policy == 'round-robin'
                  else selections[ship] % 32 == 0)
        if polish:
            candidates = [_improve_route(paths[ship], self.network.indptr, p.targets,
                                        p.means, p.variances, p.delays[ship], lower, upper, blocked, poll=poll)]
        else:
            candidates = reconnect_segment(self.network, paths[ship], blocked, rng, poll)
        counters = dict(self.state['diagnostics'])
        counters['trials'] += 1
        counters['generated'] += len(candidates)
        best_report, best_vector = self.report, self.state['chromosome']
        for candidate in candidates:
            poll()
            if candidate == paths[ship]:
                counters['unchanged'] += 1
                continue
            fleet = paths.copy()
            fleet[ship] = candidate
            report = self.candidate_report(fleet)
            counters['evaluated'] += 1
            individual_gain = report['ship_variances'][ship] < self.report['ship_variances'][ship]
            if report['fitness'][1] or report['fitness'][2]:
                counters['path_rejected'] += 1
            elif report['fitness'][3] > 0:
                counters['arrival_rejected'] += 1
                counters['individual_improvements_arrival_rejected'] += int(individual_gain)
            elif report['feasible']:
                counters['individual_improvements_without_global_gain'] += int(
                    individual_gain and report['fitness'][0] >= self.report['fitness'][0])
                counters['feasible_primary_candidates'] += int(report['fitness'][0] < self.report['fitness'][0])
            if not report['feasible'] or self.rank(report) >= self.rank(best_report):
                continue
            best_report, best_vector = report, p.encode(fleet)
        if best_vector is not self.state['chromosome']:
            best_report = self.checked_report(best_vector)
            if best_report['fitness'][0] > self.loaded_score or self.rank(best_report) >= self.rank(self.report):
                best_report, best_vector = self.report, self.state['chromosome']
        accepted = best_vector is not self.state['chromosome']
        counters['accepted'] += int(accepted)
        counters['accepted_primary'] += int(accepted and best_report['fitness'][0] < self.report['fitness'][0])
        counters['accepted_plateau'] += int(accepted and best_report['fitness'][0] == self.report['fitness'][0])
        counters['rejected'] = counters['generated']-counters['accepted']
        counters['rejected_other'] = (counters['rejected']-counters['arrival_rejected']
                                      -counters['path_rejected']-counters['unchanged'])
        selections[ship] += 1
        acceptances = self.state['ship_acceptances'].copy()
        acceptances[ship] += int(accepted)
        objective_counts = self.state['objective_ship_counts'].copy()
        maximum = max(self.report['ship_variances'])
        for i, variance in enumerate(self.report['ship_variances']):
            objective_counts[i] += int(variance == maximum)
        # Commit a full trial, including scheduler counters and the RNG, only
        # after its incumbent has passed complete-fleet and official validation.
        next_state = dict(self.state, chromosome=best_vector, iterations=iteration+1,
                          rng_state=rng.getstate(), ship_selections=selections,
                          ship_acceptances=acceptances, objective_ship_counts=objective_counts,
                          diagnostics=counters)
        self.state, self.report = next_state, best_report

    def snapshot(self, elapsed, interrupted=False):
        report = dict(self.report, seed=self.state['seed'], initial_score=self.state['initial_score'],
                      loaded_score=self.loaded_score, iterations=self.state['iterations'],
                      elapsed_search_seconds=elapsed, interrupted=interrupted,
                      ship_policy=self.state['ship_policy'], ship_selections=self.state['ship_selections'],
                      ship_acceptances=self.state['ship_acceptances'],
                      objective_ship_counts=self.state['objective_ship_counts'],
                      bottleneck_ships=[i+1 for i in bottleneck_ships(self.report['ship_variances'])],
                      diagnostics=self.state['diagnostics'], search_mode=self.state['search_mode'])
        report["performance_backend"] = self.backend
        report['acceptance'] = self.state['acceptance']
        if self.state['acceptance'] != 'greedy':
            walk = self.state['annealing']
            report['annealing'] = {k: v for k, v in walk.items()
                                   if k not in ('current_chromosome', 'samples', 'hashes', 'feasible_hashes')}
            report['annealing']['unique_current_states'] = len(walk['hashes'])
            report['annealing']['unique_feasible_states'] = len(walk['feasible_hashes'])
            current = getattr(self, '_annealing_report', self.report)
            report['annealing']['current_fitness'] = current['fitness']
            report['annealing']['current_feasible'] = current['feasible']
        if "performance" in self.state:
            report["performance"] = self.state["performance"]
        if "parallel" in self.state:
            report["worker_seeds"] = self.state["parallel"]["seeds"]
        if self.state['search_mode'] == 'lns':
            from lns import operator_weights
            report.update(lns_operators=self.state['lns_operators'], operator_stats=self.state['operator_stats'],
                          operator_weights=operator_weights(self.state['operator_stats'], self.state['lns_operators']))
        return dict(self.state, elapsed_search_seconds=elapsed, report=report)


def publish(output, snapshot, fingerprints, *, search=None):
    """Commit only strict improvements to results/, with checkpoint recovery."""
    permanent = output.resolve().name == 'results'
    recovering = False
    if permanent:
        if search is None or not getattr(search.validator, 'is_official', False):
            raise ValueError('Updating results/ requires official validation.')
        report = search.checked_report(snapshot['chromosome'])
        score = report['fitness'][0]
        checkpoint_path = output / 'checkpoint.json'
        saved = read_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
        if saved is not None:
            if any(saved.get(key) != value for key, value in fingerprints.items()):
                raise ValueError('Permanent checkpoint database or evaluator hash does not match.')
            if score > search.checked_report(saved['chromosome'])['fitness'][0]:
                return False
        existing = output / 'solution.npy'
        if existing.exists():
            with existing.open('rb') as stream:
                vector, shape = read_npy(stream)
            if shape != (search.problem.n_ships * search.problem.jump_limit,):
                raise ValueError('Malformed permanent solution; refusing to overwrite results/.')
            existing_score = search.checked_report(vector.tolist())['fitness'][0]
            if score > existing_score:
                return False
            if score == existing_score:
                # A committed improvement may have lost only its derivative exports.
                if saved is None or snapshot['chromosome'] != saved['chromosome'] or vector.tolist() != saved['chromosome']:
                    return False
                try:
                    if (json.loads((output / 'report.json').read_text(encoding='utf-8')) == saved['report']
                            and json.loads((output / 'submission.json').read_text(encoding='utf-8'))[0]['decisionVector'] == saved['chromosome']
                            and json.loads((output / 'verification.json').read_text(encoding='utf-8'))['solution_sha256'] == digest(existing)):
                        return False
                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    pass
                snapshot, recovering = saved, True
        if not recovering:
            snapshot = dict(snapshot, report=dict(snapshot['report'], **report))
    checkpoint = dict(snapshot, version=CHECKPOINT_VERSION, **fingerprints)
    if not recovering:
        atomic_json(output / 'checkpoint.json', checkpoint)
    atomic_write(output / 'solution.npy', lambda temporary: write_vector(temporary, snapshot['chromosome']))
    atomic_json(output / 'submission.json', [{
        'decisionVector': snapshot['chromosome'], 'problem': 'wormhole-transportation-network',
        'challenge': 'spoc-2-wormhole-transportation-network'}])
    atomic_json(output / 'report.json', snapshot['report'])
    if permanent:
        atomic_json(output / 'verification.json', dict(
            official_fitness=snapshot['report']['official_fitness'],
            solution_sha256=digest(output / 'solution.npy'), **fingerprints))
    return True


def run_warm_start(database, output, *, initial_solution=None, resume=None,
                   max_runtime=60., checkpoint_interval=30., seed=42,
                   max_iterations=None, progress=print, ship_policy=None, search_mode=None, operators=None,
                   workers=None, worker_seeds=None, backend=None, graph_cache=None,
                   acceptance=None, annealing=None):
    """Optimize for a new per-invocation budget, preserving the verified incumbent.

    max_iterations is an optional deterministic trial budget for programmatic
    callers. Interrupted partial trials restart from their saved random state.
    """
    setup_started = time.perf_counter()
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer.")
    if backend is not None and backend not in ("reference", "optimized", "python"):
        raise ValueError("Invalid performance backend.")
    if search_mode is not None and search_mode not in ('local', 'lns'):
        raise ValueError('Invalid search mode.')
    if operators is not None and search_mode == 'local':
        raise ValueError('Operator selection requires LNS mode.')
    if ship_policy is not None and ship_policy not in POLICIES:
        raise ValueError('Invalid ship policy.')
    if (initial_solution is None) == (resume is None):
        raise ValueError('Provide exactly one initial solution or resume checkpoint.')
    if not math.isfinite(max_runtime) or max_runtime < 0:
        raise ValueError('max_runtime must be finite and nonnegative.')
    if not math.isfinite(checkpoint_interval) or checkpoint_interval <= 0:
        raise ValueError('checkpoint_interval must be finite and positive.')
    if max_iterations is not None and (type(max_iterations) is not int or max_iterations < 0):
        raise ValueError('max_iterations must be a nonnegative integer.')
    output = Path(output)
    protected_input = initial_solution
    if resume is not None:
        saved = read_checkpoint(resume)
        protected_input = saved['initial_solution_path']
    check_output_directory(output, protected_input, resume)
    from performance_metrics import MemorySampler
    with output_lock(output), MemorySampler() as memory:
        # Recheck after locking in case another run finished during acquisition.
        check_output_directory(output, protected_input, resume)
        fingerprints = dict(database_sha256=digest(database), evaluator_sha256=digest(SOURCE))
        state = None
        if resume is not None:
            state = read_checkpoint(resume)
            check_output_directory(output, state['initial_solution_path'], resume)
            if state.get('version') != CHECKPOINT_VERSION or any(
                    state.get(key) != value for key, value in fingerprints.items()):
                raise ValueError('Checkpoint version, database or evaluator hash does not match.')
            chromosome = state['chromosome']
        else:
            with Path(initial_solution).open('rb') as stream:
                vector, shape = read_npy(stream)
            chromosome = vector.tolist()
        saved_parallel = state.get('parallel') if state is not None else None
        if saved_parallel is not None and (not isinstance(saved_parallel, dict)
                or not isinstance(saved_parallel.get('seeds'), list)
                or not saved_parallel['seeds']):
            raise ValueError('Malformed parallel checkpoint.')
        workers = workers if workers is not None else len(saved_parallel['seeds']) if saved_parallel else 1
        from parallel_search import independent_seeds
        seeds = list(worker_seeds) if worker_seeds is not None else (saved_parallel['seeds'] if saved_parallel else independent_seeds(seed, workers))
        if saved_parallel and (len(saved_parallel['seeds']) != workers or saved_parallel['seeds'] != seeds):
            raise ValueError('Resume requires the saved worker count and seeds.')
        if (len(seeds) != workers or len(set(seeds)) != workers or any(type(v) is not int for v in seeds)):
            raise ValueError('Provide exactly one distinct integer seed per worker.')
        if state is not None and workers == 1 and worker_seeds is not None and seeds != [state['seed']]:
            raise ValueError('Resume requires the saved worker seed.')
        backend = backend or (state.get('performance_backend', 'optimized') if state else 'optimized')
        problem = Problem.load(database)
        if state is None and shape != (problem.n_ships*problem.jump_limit,):
            raise ValueError('Expected a one-dimensional initial decision vector.')
        problem.decode(chromosome)  # Reject malformed values before ESA's int32 conversion.
        chromosome = [int(value) for value in chromosome]
        if state is not None:
            state = dict(state, chromosome=chromosome)
        network = Network(problem)
        progress('Loading official ESA evaluator and validating incumbent (outside search budget).')
        validator = OfficialEvaluator(database, problem.n_ships)
        search = WarmSearch(problem, network, validator, chromosome, seed, state, policy=ship_policy,
                            search_mode=search_mode, operators=operators, backend=backend,
                            acceptance=acceptance, annealing=annealing)
        def save(snapshot):
            if output.resolve().name == 'results':
                return publish(output, snapshot, fingerprints, search=search)
            return publish(output, snapshot, fingerprints)
        search.state["performance_backend"] = backend
        if workers == 1 and worker_seeds is not None and state is None:
            search.state.update(seed=seeds[0], rng_state=random.Random(seeds[0]).getstate())
        if state is None:
            search.state['initial_solution_path'] = str(Path(initial_solution).resolve())
        exported = output / 'solution.npy'
        if resume is not None and exported.exists():
            try:
                with exported.open('rb') as stream:
                    saved_vector, saved_shape = read_npy(stream)
                if saved_shape == (problem.n_ships*problem.jump_limit,):
                    exported_report = search.checked_report(saved_vector.tolist())
                else:
                    exported_report = None
            except ValueError:
                exported_report = None  # Recover malformed/infeasible derivative exports.
            if exported_report is not None and exported_report['fitness'][0] < search.loaded_score:
                raise ValueError('Existing exported solution is better than this checkpoint; load it into a fresh output directory.')
        progress(f'Loaded feasible objective {search.loaded_score:.12f}; continuing its routes.')
        previous_elapsed = search.state['elapsed_search_seconds']
        # A valid fallback exists on disk before any route editing starts.
        save(search.snapshot(previous_elapsed))
        setup_seconds = time.perf_counter()-setup_started
        if workers > 1:
            from parallel_search import run_parallel
            from shared_graph import prepare_graph
            manifest = prepare_graph(database, problem, network, graph_cache)
            snapshot = run_parallel(search, manifest, workers, seeds, max_runtime, checkpoint_interval,
                                    max_iterations, save, progress, memory)
            search.report = search.checked_report(search.state['chromosome'])
            if search.report['fitness'][0] > search.loaded_score:
                raise RuntimeError('Refusing to export a worse solution.')
            search.state['performance'].update(setup_seconds=setup_seconds,
                invocation_seconds=time.perf_counter()-setup_started)
            snapshot = search.snapshot(snapshot['elapsed_search_seconds'], snapshot['report']['interrupted'])
            save(snapshot)
            return snapshot['report']
        before_diagnostics = search.state['diagnostics'].copy()
        cpu_started = time.process_time()
        start = time.perf_counter()
        deadline, next_save = start+max_runtime, start+checkpoint_interval
        interrupted = False

        def poll():
            nonlocal next_save
            now = time.perf_counter()
            if now >= next_save:
                save(search.snapshot(previous_elapsed+now-start))
                next_save = time.perf_counter()+checkpoint_interval
            if time.perf_counter() >= deadline:
                raise TimeoutError

        completed = 0
        try:
            while max_iterations is None or completed < max_iterations:
                poll()
                before = search.report['fitness'][0]
                before_vector = search.state['chromosome']
                search.step(poll)
                completed += 1
                if search.state['chromosome'] is not before_vector:
                    now = time.perf_counter()
                    save(search.snapshot(previous_elapsed+now-start))
                    next_save = time.perf_counter()+checkpoint_interval
                if search.report['fitness'][0] < before:
                    progress(f'Trial {search.state["iterations"]}: objective {search.report["fitness"][0]:.12f}')
        except TimeoutError:
            pass
        except KeyboardInterrupt:
            interrupted = True
            progress('Interrupted; saving the best verified feasible solution.')
        elapsed = previous_elapsed+time.perf_counter()-start
        # Mandatory final validation, even for zero-budget or interrupted runs.
        search.report = search.checked_report(search.state['chromosome'])
        if search.report['fitness'][0] > search.loaded_score:
            raise RuntimeError('Refusing to export a solution worse than the loaded incumbent.')
        memory.sample()
        search.state['performance'] = dict(workers=1, worker_seeds=[search.state['seed']], backend=backend,
            search_seconds=elapsed-previous_elapsed, setup_seconds=setup_seconds,
            invocation_seconds=time.perf_counter()-setup_started, cpu_seconds=time.process_time()-cpu_started,
            memory_peak=dict(memory.peak), diagnostics={key: value-before_diagnostics[key]
                for key, value in search.state['diagnostics'].items()})
        snapshot = search.snapshot(elapsed, interrupted)
        save(snapshot)
        progress(f'Officially validated objective {search.report["fitness"][0]:.12f}; '
                 f'{output} retains its best feasible solution.')
        return snapshot['report']
