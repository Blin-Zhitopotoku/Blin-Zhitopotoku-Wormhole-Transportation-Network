"""Independent spawn workers; one authoritative ESA evaluator in the parent."""

from copy import deepcopy
from contextlib import contextmanager
import hashlib
import math
import multiprocessing as mp
import os
import random
import signal
import sys
import time
import traceback


THREAD_VARIABLES = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')


@contextmanager
def worker_environment():
    """Set before spawn, including imports executed before the worker entry point.

    Expansion uses elementwise operations, never BLAS. Unused native thread
    pools can reserve hundreds of MiB per process on Windows. The parent's
    environment is restored immediately after CreateProcess/fork-exec.
    """
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    try:
        os.environ.update({name: '1' for name in THREAD_VARIABLES})
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def independent_seeds(seed, workers):
    """Worker zero keeps the single-worker stream; others have stable streams."""
    return [seed] + [int.from_bytes(hashlib.sha256(f'wormhole:{seed}:{i}'.encode()).digest()[:8], 'big')
                     for i in range(1, workers)]


class LocalValidator:
    is_official = False

    def validate(self, chromosome, report):
        if not report['feasible'] or not all(math.isfinite(v) for v in report['fitness']):
            raise ValueError('Worker rejected infeasible incumbent.')
        return report['fitness'].copy()


def _worker(manifest, state, backend, connection, stop, max_iterations):
    # Ctrl-C is handled by the parent, which requests a cooperative checkpoint.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from shared_graph import MappedGraph
    from warm_start import WarmSearch
    started = time.perf_counter()
    cpu = time.process_time()
    try:
        with MappedGraph(manifest) as graph:
            search = WarmSearch(graph.problem, graph.network, LocalValidator(), state['chromosome'],
                                state=state, backend=backend)
            connection.send(dict(kind='ready', pid=os.getpid(), graph_bytes=graph.bytes,
                                 official_graph_loaded='networkx' in sys.modules,
                                 numerical_threads={name: os.environ.get(name) for name in THREAD_VARIABLES},
                                 setup_seconds=time.perf_counter()-started))
            deadline = connection.recv()
            previous_elapsed = state['elapsed_search_seconds']
            start = time.perf_counter()
            last_send = start
            completed = 0
            def poll():
                if stop.is_set() or time.perf_counter() >= deadline or not mp.parent_process().is_alive():
                    raise TimeoutError
            def send(kind):
                connection.send(dict(kind=kind, state=search.snapshot(previous_elapsed+time.perf_counter()-start),
                                     cpu_seconds=time.process_time()-cpu))
            try:
                while max_iterations is None or completed < max_iterations:
                    poll()
                    before = search.state['chromosome']
                    search.step(poll)
                    completed += 1
                    if search.state['chromosome'] is not before or time.perf_counter()-last_send >= 1.:
                        send('update')
                        last_send = time.perf_counter()
            except TimeoutError:
                pass
            send('done')
            # Drop exported NumPy buffers before closing a Windows file map.
            del search
    except BaseException:
        try:
            connection.send(dict(kind='error', traceback=traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass  # A killed coordinator cannot receive the cooperative exit.
    finally:
        connection.close()


def run_parallel(search, manifest, workers, seeds, seconds, checkpoint_interval,
                 max_iterations, publish, progress, memory=None):
    """Return the verified champion, with all independent streams checkpointed.

Workers may hold locally checked candidates. Every received state is checked
by the reference evaluator and ESA before it enters an authoritative checkpoint.
    """
    from warm_start import tuple_state
    saved = search.state.get('parallel')
    if saved is not None:
        if (not isinstance(saved, dict) or saved.get('version') != 1
                or saved.get('seeds') != seeds or not isinstance(saved.get('states'), list)
                or len(saved['states']) != workers):
            raise ValueError('Resume requires the saved worker count and seeds.')
        states = deepcopy(saved['states'])
        for i, state in enumerate(states):
            if state.get('seed') != seeds[i]:
                raise ValueError('Worker checkpoint seed does not match its saved stream.')
            report = search.checked_report(state['chromosome'])
            state['report'] = report  # Cached checkpoint reports are untrusted.
            if report['fitness'][0] > search.loaded_score:
                # An independent stream can lag the champion, but must never
                # exceed the original protected input's objective.
                if report['fitness'][0] > search.state['initial_score']:
                    raise ValueError('Worker checkpoint exceeds the original baseline.')
            rng = random.Random()
            rng.setstate(tuple_state(state['rng_state']))
    else:
        template = deepcopy(search.snapshot(search.state['elapsed_search_seconds']))
        template.pop('parallel', None)
        states = []
        for i, seed in enumerate(seeds):
            state = deepcopy(template)
            if i or seed != state['seed']:
                state.update(seed=seed, rng_state=random.Random(seed).getstate())
            states.append(state)
    # Never nest the portfolio inside each worker's state.
    for state in states:
        state.pop('parallel', None)
        state.pop('performance', None)
        state['performance_backend'] = search.backend
        for key in ('ship_policy', 'search_mode', 'lns_operators', 'acceptance'):
            if key in search.state:
                state[key] = deepcopy(search.state[key])
        if search.state.get('acceptance', 'greedy') != 'greedy':
            from lns import annealing_state
            config = search.state['annealing']['config']
            if 'annealing' not in state or state['annealing']['config'] != config:
                state['annealing'] = annealing_state(search.loaded_score, state['chromosome'], config)
    starts = [state['diagnostics'].copy() for state in states]
    context = mp.get_context('spawn')
    stop = context.Event()
    children, pipes, done, ready = [], [], set(), {}
    verified = [tuple(state['chromosome']) for state in states]
    worker_cpu = [0.]*workers
    interrupted = False
    failure = None
    setup_start = time.perf_counter()
    start = None
    previous_elapsed = search.state['elapsed_search_seconds']

    def snapshot():
        elapsed = 0. if start is None else time.perf_counter()-start
        search.state['parallel'] = dict(version=1, seeds=seeds, states=deepcopy(states))
        search.state['performance'] = dict(workers=workers, worker_seeds=seeds,
            backend=search.backend, search_seconds=elapsed,
            worker_setup_seconds=(time.perf_counter() if start is None else start)-setup_start,
            worker_cpu_seconds=sum(worker_cpu), worker_details=deepcopy(ready), shared_graph_bytes=max((r['graph_bytes'] for r in ready.values()), default=0),
            diagnostics={key: sum(state['diagnostics'][key]-base[key] for state, base in zip(states, starts))
                         for key in starts[0]})
        if memory is not None:
            memory.sample()
            search.state['performance']['memory_peak'] = dict(memory.peak)
            search.state['performance']['memory_by_pid'] = dict(memory.by_pid)
        return search.snapshot(previous_elapsed+elapsed, interrupted)

    def receive(i, message):
        nonlocal failure
        kind = message['kind']
        if kind == 'ready':
            ready[i] = message
            if memory is not None:
                memory.pids.add(message['pid'])
            return False
        if kind == 'error':
            failure = message['traceback']
            done.add(i)
            stop.set()
            return False
        if kind not in ('update', 'done'):
            raise RuntimeError('Unexpected worker message.')
        state = message['state']
        vector = tuple(state['chromosome'])
        # Validate every new worker incumbent, including non-winning streams.
        if vector != verified[i] or kind == 'done':
            report = search.checked_report(state['chromosome'])
            if report['fitness'][0] > search.state['initial_score']:
                raise RuntimeError('Worker produced a solution worse than the protected input.')
            state['report'] = report
            verified[i] = vector
        else:
            report = states[i]['report']
            state['report'] = report
        improved = search.rank(report) < search.rank(search.report)
        if improved:
            search.state = dict(state)
            search.report = report
            if search.state.get('acceptance', 'greedy') != 'greedy':
                # The worker's best and exploratory current can be different.
                search._annealing_report = search.candidate_report(
                    search.problem.decode(search.state['annealing']['current_chromosome']))
            progress(f'Worker {i}: objective {report["fitness"][0]:.12f}')
        states[i] = state
        worker_cpu[i] = message['cpu_seconds']
        if kind == 'done':
            done.add(i)
        return improved

    try:
        for state in states:
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(manifest, state, search.backend, child, stop, max_iterations))
            with worker_environment():
                process.start()
            child.close()
            children.append(process)
            pipes.append(parent)
        # All workers get the same absolute deadline, after all are loaded.
        while len(ready) < workers and failure is None:
            for i, pipe in enumerate(pipes):
                if i not in ready and pipe.poll(.01):
                    receive(i, pipe.recv())
                if i not in ready and not children[i].is_alive():
                    raise RuntimeError(f'Worker {i} exited during startup.')
        if failure is not None:
            raise RuntimeError(failure)
        publish(snapshot())
        start = time.perf_counter()
        for pipe in pipes:
            pipe.send(start+seconds)
        next_save = start+checkpoint_interval
        while len(done) < workers:
            try:
                changed = False
                for i, pipe in enumerate(pipes):
                    if i in done:
                        continue
                    if pipe.poll(.005):
                        changed |= receive(i, pipe.recv())
                    elif not children[i].is_alive():
                        raise RuntimeError(f'Worker {i} exited without a final checkpoint.')
                if changed or time.perf_counter() >= next_save:
                    publish(snapshot())
                    next_save = time.perf_counter()+checkpoint_interval
            except KeyboardInterrupt:
                interrupted = True
                stop.set()
                progress('Interrupted; collecting worker checkpoints.')
        result = snapshot()
        publish(result)
        if failure is not None:
            raise RuntimeError(f'Worker failed; verified checkpoint preserved.\n{failure}')
        return result
    except KeyboardInterrupt:
        # Startup has not released any worker to search yet. Keep the verified
        # fallback and all original streams, and close waiting pipes below.
        interrupted = True
        stop.set()
        result = snapshot()
        publish(result)
        return result
    finally:
        stop.set()
        for pipe in pipes:
            pipe.close()
        for process in children:
            process.join(timeout=5.)
            if process.is_alive():
                process.terminate()
                process.join()
