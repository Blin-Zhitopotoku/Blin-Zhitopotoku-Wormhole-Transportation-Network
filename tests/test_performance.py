import array
from copy import deepcopy
import gc
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from incremental_evaluation import FleetEvaluator
from lns import RepairWorkspace
from npyio import write_vector
from parallel_search import independent_seeds, LocalValidator, run_parallel, worker_environment, THREAD_VARIABLES
from shared_graph import MappedGraph, prepare_graph
from test_lns import segment_problem, small_fleet
from test_solver import ROOT, test_directory
from warm_start import WarmSearch, run_warm_start
from wormhole_solver import Network, Problem, evaluate


class IncrementalTests(unittest.TestCase):
    def test_random_fleets_include_revisits_ties_signed_times_and_invalid_edges(self):
        rng = random.Random(38)
        edges = [(a, b) for a in range(1, 7) for b in range(1, 7) if a != b and (a, b) != (2, 3)]
        p = Problem(array.array('i', [a for a, b in edges]), array.array('i', [b for a, b in edges]),
                    array.array('f', [rng.choice([0., -.1, .1, .02]) for _ in edges]),
                    array.array('f', [rng.uniform(.0001, .01) for _ in edges]),
                    [[1], [2], [3]], array.array('f', [0, .1, -.1]), 6, 24, .6)
        n = Network(p)
        engine = FleetEvaluator(p, n, cache_size=12)
        paths = [[1, 6], [2, 6], [3, 6]]
        base = evaluate(p, p.encode(paths), n)
        for trial in range(600):
            fleet = deepcopy(paths)
            for ship in rng.sample(range(3), rng.choice([1, 2, 3])):
                fleet[ship] = [rng.randrange(1, 6) for _ in range(rng.randrange(1, 24))]+[6]
            expected = evaluate(p, p.encode(fleet), n)
            self.assertEqual(engine.evaluate(fleet, base), expected)
            if trial % 7 == 0:
                paths, base = fleet, expected
        self.assertLessEqual(len(engine.cache), 12)
        self.assertGreater(engine.trace_hits, 0)

    def test_penalty_changes_on_unchanged_ship_and_rank_cap(self):
        p, paths = small_fleet()
        n = Network(p)
        engine = FleetEvaluator(p, n)
        base = evaluate(p, p.encode(paths), n)
        fleet = [[1, 5], [2, 5]]
        self.assertEqual(engine.evaluate(fleet, base), evaluate(p, p.encode(fleet), n))
        # An early visit to ship 1's node must penalize ship 1, too.
        p = Problem(array.array('i', [1, 2, 2]), array.array('i', [2, 1, 3]),
                    array.array('f', [0, 0, 0]), array.array('f', [.1, .1, .1]),
                    [[1], [2]], array.array('f', [0, 0]), 3, 32, 1.)
        n = Network(p)
        engine = FleetEvaluator(p, n)
        paths = [[1, 2, 3], [2, 3]]
        base = evaluate(p, p.encode(paths), n)
        fleet = [[1, 2]*13+[3], paths[1]]
        result = engine.evaluate(fleet, base)
        self.assertEqual(result, evaluate(p, p.encode(fleet), n))
        self.assertGreater(result['ship_variances'][1], base['ship_variances'][1])

    def test_zero_termination_and_fractional_inputs_keep_reference_semantics(self):
        p, paths = small_fleet()
        n = Network(p)
        engine = FleetEvaluator(p, n)
        base = evaluate(p, p.encode(paths), n)
        for path in ([1, 0, 3, 5], [1., 3., 5.]):
            fleet = [path, paths[1]]
            self.assertEqual(engine.evaluate(fleet, base), evaluate(p, p.encode(fleet), n))
        with self.assertRaises(ValueError):
            engine.evaluate([[1.5, 5], paths[1]], base)

    def test_provisional_worker_reports_do_not_claim_official_validation(self):
        p, paths = small_fleet()
        search = WarmSearch(p, Network(p), LocalValidator(), p.encode(paths))
        self.assertFalse(search.report['official_validated'])
        self.assertNotIn('official_fitness', search.report)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy acceleration optional.')
class BeamEquivalenceTests(unittest.TestCase):
    def test_all_segment_sizes_and_signed_means_preserve_proposals_and_rng(self):
        for size in (3, 5, 10, 20):
            for sign in (-1., 1.):
                p, paths, _ = segment_problem(size, sign)
                n = Network(p)
                report = evaluate(p, p.encode(paths), n)
                for seed in range(8):
                    results, streams = [], []
                    for backend in ('reference', 'python', 'optimized'):
                        rng = random.Random(seed)
                        results.append(RepairWorkspace(n, backend=backend).repair_segment(
                            paths, report, 0, size, rng, lambda: None))
                        streams.append(rng.getstate())
                    self.assertEqual(results[0], results[1])
                    self.assertEqual(results[0], results[2])
                    self.assertEqual(streams[0], streams[2])

    def test_numpy_unavailable_uses_python_without_breaking_solver(self):
        p, paths = small_fleet()
        original = __import__
        def unavailable(name, *args, **kwargs):
            if name == 'numpy':
                raise ImportError('unavailable')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=unavailable):
            workspace = RepairWorkspace(Network(p))
        self.assertIsNone(workspace.numpy_arrays)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'networkx', 'matplotlib', 'loguru')),
                     'Official validation dependencies required.')
class ParallelTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.context = test_directory()
        self.directory = self.context.__enter__()
        self.p, self.paths = small_fleet()
        self.database = self.directory / 'graph.npz'
        p = self.p
        np.savez(self.database, edges=np.array(list(zip(p.sources, p.targets)), dtype=np.int32),
                 meanvar=np.array(list(zip(p.means, p.variances))), origins=np.array(p.origins, dtype=np.int32),
                 delays=np.array(p.delays), destination=np.array(p.destination),
                 jump_limit=np.array(p.jump_limit), window=np.array(p.window))
        self.initial = self.directory / 'initial.npy'
        write_vector(self.initial, p.encode(self.paths))
        self.original = self.initial.read_bytes()
        self.cache = self.directory / 'cache'

    def tearDown(self):
        self.assertEqual(self.initial.read_bytes(), self.original)
        gc.collect()
        self.context.__exit__(None, None, None)

    def run_search(self, output, **kwargs):
        options = dict(initial_solution=self.initial, workers=2, seed=13, search_mode='lns',
                       graph_cache=self.cache, max_runtime=30., max_iterations=12, progress=lambda _: None)
        options.update(kwargs)
        if options.get('resume'):
            options['initial_solution'] = None
        return run_warm_start(self.database, self.directory / output, **options)

    def test_read_only_mappings_equal_reference_and_reuse_cache(self):
        n = Network(self.p)
        manifest = prepare_graph(self.database, self.p, n, self.cache)
        self.assertEqual(prepare_graph(self.database, self.p, n, self.cache), manifest)
        with MappedGraph(manifest) as graph:
            for a in range(1, 6):
                for b in range(1, 6):
                    self.assertEqual(graph.network.edge(a, b), n.edge(a, b))
            self.assertEqual(evaluate(graph.problem, self.p.encode(self.paths), graph.network),
                             evaluate(self.p, self.p.encode(self.paths), n))
            with self.assertRaises(TypeError):
                graph.problem.means[0] = 42.

    def test_cache_corruption_is_detected(self):
        manifest = prepare_graph(self.database, self.p, Network(self.p), self.cache)
        binary = __import__('pathlib').Path(manifest).with_name('graph.bin')
        with binary.open('r+b') as stream:
            stream.write(b'xxxx')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            prepare_graph(self.database, self.p, Network(self.p), self.cache)

    def test_spawn_official_validation_and_deterministic_resume(self):
        full = self.run_search('full', max_iterations=24)
        self.run_search('split')
        resumed = self.run_search('split', resume=self.directory / 'split/checkpoint.json')
        self.assertEqual(full['fitness'], resumed['fitness'])
        a = json.loads((self.directory / 'full/checkpoint.json').read_text())
        b = json.loads((self.directory / 'split/checkpoint.json').read_text())
        for first, second in zip(a['parallel']['states'], b['parallel']['states']):
            for key in ('chromosome', 'rng_state', 'iterations', 'diagnostics', 'ship_selections'):
                self.assertEqual(first[key], second[key])
            self.assertTrue(second['report']['official_validated'])
        self.assertTrue(resumed['official_validated'])
        self.assertEqual(resumed['performance']['workers'], 2)
        self.assertLessEqual(resumed['fitness'][0], evaluate(self.p, self.p.encode(self.paths))['fitness'][0])

    def test_resume_restores_worker_count_and_refuses_seed_change(self):
        self.run_search('saved', max_iterations=1)
        path = self.directory / 'saved/checkpoint.json'
        self.run_search('saved', resume=path, workers=None, max_iterations=0)
        for kwargs in (dict(workers=1), dict(worker_seeds=[99, 100])):
            with self.assertRaisesRegex(ValueError, 'saved worker'):
                self.run_search('saved', resume=path, **kwargs)

    def test_resume_recomputes_cached_reports_and_applies_operator_override(self):
        self.run_search('saved', max_iterations=1)
        path = self.directory / 'saved/checkpoint.json'
        state = json.loads(path.read_text())
        for worker in state['parallel']['states']:
            worker['report']['fitness'][0] = -100.
        path.write_text(json.dumps(state))
        self.run_search('saved', resume=path, max_iterations=0, operators=['segment-3'])
        state = json.loads(path.read_text())
        for worker in state['parallel']['states']:
            self.assertGreaterEqual(worker['report']['fitness'][0], 0.)
            self.assertTrue(worker['report']['official_validated'])
            self.assertEqual(worker['lns_operators'], ['segment-3'])

    def test_zero_budget_still_exports_verified_baseline(self):
        result = self.run_search('zero', max_runtime=0.)
        self.assertEqual(result['fitness'], evaluate(self.p, self.p.encode(self.paths))['fitness'])
        self.assertTrue(result['official_validated'])
        self.assertEqual(result['performance']['diagnostics']['trials'], 0)

    def test_lagging_resumed_worker_cannot_replace_better_loaded_champion(self):
        result = self.run_search('lagging', max_iterations=24)
        path = self.directory / 'lagging/checkpoint.json'
        state = json.loads(path.read_text())
        seed = state['parallel']['seeds'][1]
        lagging = WarmSearch(self.p, Network(self.p), LocalValidator(), self.p.encode(self.paths),
                             seed=seed, search_mode='lns').snapshot(0.)
        lagging['initial_solution_path'] = str(self.initial.resolve())
        self.assertGreater(lagging['report']['fitness'][0], result['fitness'][0])
        state['parallel']['states'][1] = lagging
        path.write_text(json.dumps(state))
        resumed = self.run_search('lagging', resume=path, max_iterations=0)
        self.assertEqual(resumed['fitness'], result['fitness'])
        self.assertTrue(resumed['official_validated'])

    def test_ctrl_c_during_worker_startup_exports_verified_fallback(self):
        with patch('multiprocessing.process.BaseProcess.start', side_effect=KeyboardInterrupt):
            result = self.run_search('interrupted')
        self.assertTrue(result['interrupted'])
        self.assertTrue(result['official_validated'])
        state = json.loads((self.directory / 'interrupted/checkpoint.json').read_text())
        self.assertEqual(state['chromosome'], self.p.encode(self.paths))
        self.assertEqual(len(state['parallel']['states']), 2)

    def test_bad_worker_and_seed_arguments(self):
        for kwargs in (dict(workers=0), dict(workers=-1), dict(workers=1.5),
                       dict(worker_seeds=[1]), dict(worker_seeds=[1, 1])):
            with self.assertRaises(ValueError):
                self.run_search('invalid', **kwargs)

    def test_killed_coordinator_leaves_resumable_official_checkpoint(self):
        folder = self.directory / 'killed'
        command = [sys.executable, str(ROOT / 'wormhole_solver.py'), '--database', str(self.database),
                   '--graph-cache', str(self.cache), '--output', str(folder)]
        process = subprocess.Popen(command+['--initial-solution', str(self.initial), '--workers', '2',
            '--search-mode', 'lns', '--max-runtime', '60', '--checkpoint-interval', '.05'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        checkpoint = folder / 'checkpoint.json'
        try:
            deadline = time.monotonic()+25.
            while time.monotonic() < deadline:
                if checkpoint.exists():
                    try:
                        state = json.loads(checkpoint.read_text())
                        if state.get('parallel'):
                            break
                    except (PermissionError, FileNotFoundError):
                        pass  # A concurrent Windows replacement may hold the file.
                if process.poll() is not None:
                    self.fail('Coordinator exited before creating a parallel checkpoint.')
                time.sleep(.025)
            else:
                self.fail('Parallel checkpoint was not published.')
            process.kill()
            process.wait(timeout=10.)
            # Children detect parent death cooperatively and release mapped files.
            result = subprocess.run(command+['--resume', str(checkpoint), '--max-runtime', '0'],
                                    capture_output=True, text=True, timeout=30.)
            self.assertEqual(result.returncode, 0, result.stderr)
            restored = json.loads(checkpoint.read_text())
            self.assertTrue(restored['report']['official_validated'])
            self.assertLessEqual(restored['report']['fitness'][0], restored['initial_score'])
            self.assertEqual(len(restored['parallel']['states']), 2)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10.)


class SeedTests(unittest.TestCase):
    def test_seed_derivation_independent_of_hash_randomization(self):
        seeds = independent_seeds(42, 4)
        self.assertEqual(seeds, independent_seeds(42, 4))
        self.assertEqual(seeds[0], 42)
        self.assertEqual(len(set(seeds)), 4)
        self.assertNotEqual(seeds[1:], independent_seeds(43, 4)[1:])

    def test_native_thread_settings_are_restored_on_success_and_error(self):
        original = dict(os.environ)
        for fail in (False, True):
            try:
                with worker_environment():
                    self.assertTrue(all(os.environ[name] == '1' for name in THREAD_VARIABLES))
                    if fail:
                        raise RuntimeError('test')
            except RuntimeError:
                pass
            self.assertEqual(dict(os.environ), original)


class PortableSpawnTests(unittest.TestCase):
    """Exercise POSIX/Windows spawn and mmap even without optional packages."""

    def test_spawn_shares_graph_without_importing_official_networkx_graph(self):
        with test_directory() as directory:
            p, paths = small_fleet()
            n = Network(p)
            database = directory / 'hash-only.fixture'
            database.write_bytes(b'portable graph fixture')
            manifest = prepare_graph(database, p, n, directory / 'cache')
            search = WarmSearch(p, n, LocalValidator(), p.encode(paths), seed=42,
                                search_mode='lns', backend='python', acceptance='annealing')
            result = run_parallel(search, manifest, 2, independent_seeds(42, 2), 20., 1., 8,
                                  lambda _: None, lambda _: None)
            self.assertEqual(len(result['parallel']['states']), 2)
            for detail in result['performance']['worker_details'].values():
                self.assertFalse(detail['official_graph_loaded'])
                self.assertTrue(all(value == '1' for value in detail['numerical_threads'].values()))
            for state in result['parallel']['states']:
                self.assertEqual(state['iterations'], 8)
                self.assertEqual(state['acceptance'], 'annealing')
                self.assertIn('current_chromosome', state['annealing'])
            self.assertFalse(result['report']['official_validated'])
            current = evaluate(p, result['annealing']['current_chromosome'], n)
            self.assertEqual(result['report']['annealing']['current_fitness'], current['fitness'])


if __name__ == '__main__':
    unittest.main()
