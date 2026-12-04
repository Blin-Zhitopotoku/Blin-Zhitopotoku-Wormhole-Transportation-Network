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
    """Protect the repository baseline, input file, and unrelated previous runs."""
    output = Path(output)
    if same_path(output, ROOT / 'results'):
        raise ValueError('The original results/ baseline is protected; choose another --output directory.')
    continuing = resume is not None and same_path(resume, output / 'checkpoint.json')
    for name in ARTIFACTS:
        target = output / name
        if initial_solution is not None and same_path(target, initial_solution):
            raise ValueError('Output would overwrite the initial solution; choose another --output directory.')
        for baseline_name in ARTIFACTS[:3]:
            if same_path(target, ROOT / 'results' / baseline_name):
                raise ValueError('An output file aliases the protected baseline.')
        if target.exists() and not continuing:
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
        os.replace(temporary, path)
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
    """The state changes only after a complete, officially verified trial."""

    def __init__(self, problem, network, validator, chromosome, seed=42, state=None):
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

    def checked_report(self, chromosome):
        report = evaluate(self.problem, chromosome, self.network)
        fitness = self.validator.validate(chromosome, report)
        report.update(fitness=fitness, official_fitness=fitness, official_validated=True)
        return report

    @staticmethod
    def rank(report):
        # Improve secondary bottlenecks on a minimax plateau, without accepting
        # an increase in the official primary objective.
        return (report['fitness'][0], *sorted(report['ship_variances'], reverse=True))

    def step(self, poll):
        p = self.problem
        rng = random.Random()
        rng.setstate(tuple_state(self.state['rng_state']))
        iteration = self.state['iterations']
        order = sorted(range(p.n_ships), key=lambda i: -self.report['ship_variances'][i])
        ship = order[iteration % p.n_ships]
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
        if iteration < p.n_ships:
            candidates = [_improve_route(paths[ship], self.network.indptr, p.targets,
                                        p.means, p.variances, p.delays[ship], lower, upper, blocked, poll=poll)]
        else:
            candidates = reconnect_segment(self.network, paths[ship], blocked, rng, poll)
        best_report, best_vector = self.report, self.state['chromosome']
        for candidate in candidates:
            poll()
            if candidate == paths[ship]:
                continue
            fleet = paths.copy()
            fleet[ship] = candidate
            vector = p.encode(fleet)
            report = evaluate(p, vector, self.network)
            if not report['feasible'] or self.rank(report) >= self.rank(best_report):
                continue
            best_report, best_vector = report, vector
        if best_vector is not self.state['chromosome']:
            best_report = self.checked_report(best_vector)
            if best_report['fitness'][0] > self.loaded_score or self.rank(best_report) >= self.rank(self.report):
                best_report, best_vector = self.report, self.state['chromosome']
        # If a deadline or Ctrl+C interrupted this trial, these assignments were
        # not reached. Checkpoints keep the previous vector AND random state.
        next_state = dict(self.state, chromosome=best_vector, iterations=iteration+1,
                          rng_state=rng.getstate())
        self.state, self.report = next_state, best_report

    def snapshot(self, elapsed, interrupted=False):
        report = dict(self.report, seed=self.state['seed'], initial_score=self.state['initial_score'],
                      loaded_score=self.loaded_score, iterations=self.state['iterations'],
                      elapsed_search_seconds=elapsed, interrupted=interrupted)
        return dict(self.state, elapsed_search_seconds=elapsed, report=report)


def publish(output, snapshot, fingerprints):
    """checkpoint.json is authoritative if a process dies between file exports."""
    checkpoint = dict(snapshot, version=CHECKPOINT_VERSION, **fingerprints)
    atomic_json(output / 'checkpoint.json', checkpoint)
    atomic_write(output / 'solution.npy', lambda temporary: write_vector(temporary, snapshot['chromosome']))
    atomic_json(output / 'submission.json', [{
        'decisionVector': snapshot['chromosome'], 'problem': 'wormhole-transportation-network',
        'challenge': 'spoc-2-wormhole-transportation-network'}])
    atomic_json(output / 'report.json', snapshot['report'])


def run_warm_start(database, output, *, initial_solution=None, resume=None,
                   max_runtime=60., checkpoint_interval=30., seed=42,
                   max_iterations=None, progress=print):
    """Optimize for a new per-invocation budget, preserving the verified incumbent.

    max_iterations is an optional deterministic trial budget for programmatic
    callers. Interrupted partial trials restart from their saved random state.
    """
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
    with output_lock(output):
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
        search = WarmSearch(problem, network, validator, chromosome, seed, state)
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
        publish(output, search.snapshot(previous_elapsed), fingerprints)
        start = time.perf_counter()
        deadline, next_save = start+max_runtime, start+checkpoint_interval
        interrupted = False

        def poll():
            nonlocal next_save
            now = time.perf_counter()
            if now >= next_save:
                publish(output, search.snapshot(previous_elapsed+now-start), fingerprints)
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
                    publish(output, search.snapshot(previous_elapsed+now-start), fingerprints)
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
        snapshot = search.snapshot(elapsed, interrupted)
        publish(output, snapshot, fingerprints)
        progress(f'Officially validated solution and checkpoint written to {output}.')
        return snapshot['report']
