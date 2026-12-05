"""Warm-start safety, actual ESA validation, and crash/restart integration."""

import importlib.util
import itertools
import os
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from npyio import read_npy, write_vector
from test_solver import ROOT, test_directory
import warm_start as warm
from wormhole_solver import Problem, Network, evaluate, solve


DEPENDENCIES = all(importlib.util.find_spec(name) for name in ('numpy', 'networkx', 'matplotlib', 'loguru'))


class OutputSafetyTests(unittest.TestCase):
    def test_results_allowed_but_experimental_inputs_are_protected(self):
        warm.check_output_directory(ROOT / 'results', ROOT / 'results/solution.npy')
        with test_directory() as directory:
            source = directory / 'solution.npy'
            source.write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'initial solution'):
                warm.check_output_directory(directory, initial_solution=source)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                warm.check_output_directory(directory)
            self.assertEqual(source.read_bytes(), b'original')

    def test_atomic_failure_preserves_complete_checkpoint(self):
        with test_directory() as directory:
            path = directory / 'checkpoint.json'
            warm.atomic_json(path, {'generation': 1})
            with patch.object(warm.os, 'replace', side_effect=OSError('simulated disk failure')):
                with self.assertRaises(OSError):
                    warm.atomic_json(path, {'generation': 2})
            self.assertEqual(json.loads(path.read_text()), {'generation': 1})
            self.assertEqual(list(directory.glob('*.tmp')), [])

    def test_hard_link_to_initial_solution_is_protected(self):
        with test_directory() as directory:
            source = directory / 'initial.npy'
            source.write_bytes(b'original')
            output = directory / 'output'
            output.mkdir()
            try:
                os.link(source, output / 'solution.npy')
            except OSError as exc:
                self.skipTest(f'Hard links unavailable: {exc}')
            with self.assertRaisesRegex(ValueError, 'initial solution'):
                warm.check_output_directory(output, initial_solution=source)
            self.assertEqual(source.read_bytes(), b'original')

    def test_concurrent_writer_is_rejected_and_lock_is_reusable(self):
        with test_directory() as directory:
            with warm.output_lock(directory):
                with self.assertRaisesRegex(RuntimeError, 'Another optimizer'):
                    with warm.output_lock(directory):
                        self.fail('second writer acquired lock')
            with warm.output_lock(directory):
                pass


@unittest.skipUnless(DEPENDENCIES, 'Install requirements-validation.txt for official warm-start tests.')
class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.context = test_directory()
        self.directory = self.context.__enter__()
        self.database = self.directory / 'database.npz'
        self.initial = self.directory / 'initial.npy'
        self.output = self.directory / 'optimized'
        self.make_fixture()
        self.original_bytes = self.initial.read_bytes()

    def tearDown(self):
        self.assertEqual(self.initial.read_bytes(), self.original_bytes)
        self.context.__exit__(None, None, None)

    def make_fixture(self, retain_detour=False, window=1., delays=None):
        import numpy as np
        edges = [[1, 13], [1, 14], [14, 13]] + [[i, 13] for i in range(2, 13)]
        mv = [[0, .1 if retain_detour else .02], [0, .02], [0, .02]] + [[0, .001]]*11
        np.savez(self.database, edges=np.array(edges, dtype=np.int32), meanvar=np.array(mv),
                 origins=np.arange(1, 13, dtype=np.int32).reshape(12, 1),
                 delays=np.array([0.]*12 if delays is None else delays),
                 destination=np.array(13), jump_limit=np.array(5), window=np.array(window))
        self.problem = Problem.load(self.database)
        self.paths = [[1, 14, 13]] + [[i, 13] for i in range(2, 13)]
        self.vector = self.problem.encode(self.paths)
        write_vector(self.initial, self.vector)
        self.original_bytes = self.initial.read_bytes()

    def optimize(self, **kwargs):
        options = dict(initial_solution=self.initial, max_runtime=30., max_iterations=1,
                       checkpoint_interval=30., progress=lambda _: None)
        options.update(kwargs)
        if options.get('resume') is not None:
            options['initial_solution'] = None
        return warm.run_warm_start(self.database, self.output, **options)

    def checkpoint(self):
        return json.loads((self.output / 'checkpoint.json').read_text())

    def saved_vector(self):
        with (self.output / 'solution.npy').open('rb') as stream:
            return read_npy(stream)[0].tolist()

    def test_continues_loaded_routes_and_validates_input_candidate_final(self):
        calls = []
        validate = warm.OfficialEvaluator.validate
        def record(validator, vector, report):
            result = validate(validator, vector, report)
            calls.append((list(vector), result))
            return result
        with patch.object(warm.OfficialEvaluator, 'validate', new=record), \
                patch('wormhole_solver.solve', side_effect=AssertionError('cold solve was called')):
            report = self.optimize()
        initial_score = evaluate(self.problem, self.vector)['fitness'][0]
        self.assertLess(report['fitness'][0], initial_score)
        self.assertEqual(report['paths'][0], [1, 13])
        self.assertEqual(report['paths'][1:], self.paths[1:])
        self.assertGreaterEqual(len(calls), 3)
        self.assertEqual(calls[0][0], self.vector)
        self.assertEqual(calls[-1][0], self.saved_vector())
        self.assertTrue(report['official_validated'])
        self.assertEqual(self.checkpoint()['chromosome'], self.saved_vector())

    def test_zero_budget_exports_only_verified_loaded_solution(self):
        report = self.optimize(max_runtime=0.)
        self.assertEqual(self.saved_vector(), self.vector)
        self.assertEqual(report['iterations'], 0)
        self.assertTrue(report['feasible'])
        self.assertTrue(report['official_validated'])

    def test_results_change_only_on_strict_official_improvement(self):
        self.output = self.directory / 'results'
        self.optimize(max_runtime=0.)
        def artifacts():
            return {name: (self.output / name).read_bytes() for name in warm.ARTIFACTS}
        original = artifacts()
        self.optimize(max_runtime=0.)  # Equal score must leave all artifacts intact.
        self.assertEqual(artifacts(), original)
        improved = self.optimize(max_iterations=1)
        self.assertLess(improved['fitness'][0], improved['loaded_score'])
        best = artifacts()
        self.assertNotEqual(best, original)
        self.optimize(max_runtime=0.)  # Worse external input must not replace the best.
        self.assertEqual(artifacts(), best)
        warm.run_warm_start(self.database, self.output,
                            initial_solution=self.output / 'solution.npy',
                            max_runtime=0., progress=lambda _: None)
        self.assertEqual(artifacts(), best)
        self.optimize(resume=self.output / 'checkpoint.json', max_iterations=1)
        self.assertEqual(artifacts(), best)  # Resume heartbeat/final metadata stays in memory.

    def test_results_recover_better_checkpoint_after_partial_export(self):
        self.output = self.directory / 'results'
        self.optimize(max_runtime=0.)
        atomic_write = warm.atomic_write
        def fail_solution(path, writer):
            if path.name == 'solution.npy':
                raise OSError('process died after checkpoint')
            atomic_write(path, writer)
        with patch.object(warm, 'atomic_write', side_effect=fail_solution):
            with self.assertRaises(OSError):
                self.optimize(max_iterations=1)
        self.assertNotEqual(self.saved_vector(), self.checkpoint()['chromosome'])
        best_checkpoint = (self.output / 'checkpoint.json').read_bytes()
        self.optimize(max_runtime=0.)  # An older NPY must not overwrite the better checkpoint.
        self.assertEqual((self.output / 'checkpoint.json').read_bytes(), best_checkpoint)
        self.optimize(resume=self.output / 'checkpoint.json', max_runtime=0.)
        self.assertEqual(self.saved_vector(), self.checkpoint()['chromosome'])

    def test_results_reject_unofficial_publisher(self):
        self.output = self.directory / 'results'
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'official validation'):
            warm.publish(self.output, {}, {})
        self.assertEqual(list(self.output.iterdir()), [])

    def test_results_recover_exports_after_solution_was_already_replaced(self):
        self.output = self.directory / 'results'
        self.optimize(max_runtime=0.)
        atomic_json = warm.atomic_json
        def fail_submission(path, value):
            if path.name == 'submission.json':
                raise OSError('process died after solution export')
            atomic_json(path, value)
        with patch.object(warm, 'atomic_json', side_effect=fail_submission):
            with self.assertRaises(OSError):
                self.optimize(max_iterations=1)
        committed = (self.output / 'checkpoint.json').read_bytes()
        self.assertEqual(self.saved_vector(), self.checkpoint()['chromosome'])
        self.optimize(resume=self.output / 'checkpoint.json', max_runtime=0.)
        self.assertEqual((self.output / 'checkpoint.json').read_bytes(), committed)
        self.assertEqual(json.loads((self.output / 'report.json').read_text()), self.checkpoint()['report'])
        self.assertEqual(json.loads((self.output / 'submission.json').read_text())[0]['decisionVector'], self.saved_vector())

    def test_worse_candidate_is_never_exported(self):
        # The direct edge is more expensive on this fixture.
        self.make_fixture(retain_detour=True)
        with patch.object(warm, '_improve_route', return_value=[1, 13]):
            report = self.optimize()
        self.assertEqual(self.saved_vector(), self.vector)
        self.assertEqual(report['fitness'][0], report['loaded_score'])

    def test_infeasible_candidate_is_never_exported(self):
        with patch.object(warm, '_improve_route', return_value=[1, 12, 13]):
            report = self.optimize()
        self.assertEqual(self.saved_vector(), self.vector)
        self.assertTrue(report['feasible'])

    def test_invalid_loaded_solution_fails_before_checkpoint(self):
        self.vector[0] = 14  # Legal node, wrong ship origin.
        write_vector(self.initial, self.vector)
        self.original_bytes = self.initial.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Official evaluator rejected'):
            self.optimize()
        self.assertFalse((self.output / 'checkpoint.json').exists())
        self.assertFalse((self.output / 'solution.npy').exists())

    def test_malformed_shape_and_fractional_nodes_are_rejected(self):
        import numpy as np
        for index, vector in enumerate((np.zeros((12, 5), dtype=int), np.array(self.vector, dtype=float)+.5)):
            with self.subTest(index=index):
                np.save(self.initial, vector)
                self.original_bytes = self.initial.read_bytes()
                with self.assertRaises(ValueError):
                    self.optimize()
        self.assertFalse((self.output / 'checkpoint.json').exists())

    def test_integer_valued_float_npy_is_supported(self):
        import numpy as np
        np.save(self.initial, np.array(self.vector, dtype=np.float64))
        self.original_bytes = self.initial.read_bytes()
        self.optimize(max_runtime=0.)
        self.assertEqual(self.saved_vector(), self.vector)

    def test_resume_restores_random_stream_and_iteration_position(self):
        self.make_fixture(retain_detour=True)
        self.optimize(max_iterations=17)
        first = self.checkpoint()
        self.optimize(resume=self.output / 'checkpoint.json', max_iterations=18, seed=999)
        resumed = self.checkpoint()
        self.assertEqual(resumed['iterations'], 35)
        self.assertEqual(resumed['seed'], 42)  # Resume ignores the new seed.
        uninterrupted_output = self.directory / 'uninterrupted'
        warm.run_warm_start(self.database, uninterrupted_output, initial_solution=self.initial,
                            max_runtime=30., max_iterations=35, progress=lambda _: None)
        uninterrupted = json.loads((uninterrupted_output / 'checkpoint.json').read_text())
        self.assertNotEqual(first['rng_state'], uninterrupted['rng_state'])
        for key in ('rng_state', 'iterations', 'chromosome'):
            self.assertEqual(resumed[key], uninterrupted[key])

    def test_deadline_during_partial_trial_keeps_checkpoint_state(self):
        self.make_fixture(retain_detour=True)
        network = Network(self.problem)
        validator = warm.OfficialEvaluator(self.database)
        search = warm.WarmSearch(self.problem, network, validator, self.vector)
        for _ in range(12):
            search.step(lambda: None)
        before = json.dumps(search.state)
        count = itertools.count()
        def poll():
            if next(count) >= 1:
                raise TimeoutError
        with self.assertRaises(TimeoutError):
            search.step(poll)
        self.assertEqual(json.dumps(search.state), before)

    def test_ctrl_c_preserves_improved_incumbent_and_can_resume(self):
        original_step = warm.WarmSearch.step
        calls = 0
        def interrupted_step(search, poll):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
            original_step(search, poll)
        with patch.object(warm.WarmSearch, 'step', new=interrupted_step):
            report = self.optimize(max_iterations=3)
        self.assertTrue(report['interrupted'])
        self.assertLess(report['fitness'][0], report['loaded_score'])
        self.assertEqual(report['iterations'], 1)
        resumed = self.optimize(resume=self.output / 'checkpoint.json', max_iterations=1)
        self.assertFalse(resumed['interrupted'])
        self.assertLessEqual(resumed['fitness'][0], report['fitness'][0])
        self.assertEqual(resumed['iterations'], 2)

    def test_periodic_checkpoint_heartbeat_and_runtime_limit(self):
        clock = itertools.count(0., .05)
        with patch.object(warm.time, 'perf_counter', side_effect=lambda: next(clock)), \
                patch.object(warm, 'publish', wraps=warm.publish) as publish:
            report = self.optimize(max_runtime=.6, checkpoint_interval=.1, max_iterations=100)
        self.assertGreaterEqual(publish.call_count, 3)  # Initial, heartbeat(s), final.
        self.assertLess(report['iterations'], 100)
        for call in publish.call_args_list:
            self.assertTrue(call.args[1]['report']['official_validated'])
            self.assertLessEqual(call.args[1]['report']['fitness'][0], report['initial_score'])

    def test_resume_uses_authoritative_checkpoint_after_partial_export_failure(self):
        atomic_write = warm.atomic_write
        writes = 0
        def fail_export(path, writer):
            nonlocal writes
            if path.name == 'solution.npy':
                writes += 1
                if writes == 2:
                    raise OSError('process died after committing checkpoint')
            atomic_write(path, writer)
        with patch.object(warm, 'atomic_write', side_effect=fail_export):
            with self.assertRaises(OSError):
                self.optimize()
        self.assertNotEqual(self.saved_vector(), self.checkpoint()['chromosome'])
        report = self.optimize(resume=self.output / 'checkpoint.json', max_runtime=0.)
        self.assertEqual(self.saved_vector(), self.checkpoint()['chromosome'])
        self.assertLess(report['fitness'][0], report['initial_score'])

    def test_checkpoint_wrong_database_evaluator_and_version_rejected(self):
        self.optimize(max_runtime=0.)
        checkpoint = self.output / 'checkpoint.json'
        original = self.checkpoint()
        for key, value in [('database_sha256', 'wrong'), ('evaluator_sha256', 'wrong'), ('version', -1)]:
            with self.subTest(key=key):
                warm.atomic_json(checkpoint, dict(original, **{key: value}))
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    self.optimize(resume=checkpoint)
        warm.atomic_json(checkpoint, original)

    def test_resume_cannot_target_original_input_directory(self):
        # Input is deliberately named solution.npy to exercise alias protection.
        original = self.directory / 'solution.npy'
        original.write_bytes(self.original_bytes)
        warm.run_warm_start(self.database, self.output, initial_solution=original,
                            max_runtime=0., progress=lambda _: None)
        copied = self.directory / 'checkpoint.json'
        copied.write_bytes((self.output / 'checkpoint.json').read_bytes())
        with self.assertRaisesRegex(ValueError, 'initial solution'):
            warm.run_warm_start(self.database, self.directory, resume=copied, max_runtime=0.)
        self.assertEqual(original.read_bytes(), self.original_bytes)

    def test_nonrepresentable_window_boundary_matches_official(self):
        self.make_fixture(window=.6, delays=[0, .6]+[0]*10)
        report = self.optimize(max_runtime=0.)
        self.assertEqual(report['fitness'][3], 0.)

    def test_original_solver_and_runtime_limit_remain_operational(self):
        vector, report = solve(self.problem, restarts=1, attempts=2, seed=42, progress=lambda _: None)
        warm.OfficialEvaluator(self.database).validate(vector, report)
        with self.assertRaises(RuntimeError):
            solve(self.problem, max_runtime=0., progress=lambda _: None)

    def test_older_checkpoint_cannot_overwrite_better_export(self):
        self.optimize(max_runtime=0.)
        original = self.checkpoint()
        self.optimize(resume=self.output / 'checkpoint.json', max_iterations=1)
        best_bytes = (self.output / 'solution.npy').read_bytes()
        # Simulate manually restoring an old canonical checkpoint.
        warm.atomic_json(self.output / 'checkpoint.json', original)
        with self.assertRaisesRegex(ValueError, 'better than this checkpoint'):
            self.optimize(resume=self.output / 'checkpoint.json', max_runtime=0.)
        self.assertEqual((self.output / 'solution.npy').read_bytes(), best_bytes)

    def test_incomplete_checkpoint_is_rejected(self):
        self.output.mkdir()
        warm.atomic_json(self.output / 'checkpoint.json', {'version': 1})
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.optimize(resume=self.output / 'checkpoint.json')

    def test_real_process_death_releases_lock_and_resumes_checkpoint(self):
        script = """
import os, sys
from pathlib import Path
import warm_start as warm
publish = warm.publish
calls = 0
def stop_after_commit(*args):
    global calls
    publish(*args)
    calls += 1
    if calls == 2:
        os._exit(23)
warm.publish = stop_after_commit
warm.run_warm_start(Path(sys.argv[1]), Path(sys.argv[3]), initial_solution=Path(sys.argv[2]),
                    max_runtime=30, max_iterations=1)
"""
        killed = subprocess.run([sys.executable, '-c', script, str(self.database),
                                 str(self.initial), str(self.output)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(killed.returncode, 23, killed.stdout+killed.stderr)
        checkpoint = self.checkpoint()
        self.assertEqual(checkpoint['iterations'], 1)
        report = self.optimize(resume=self.output / 'checkpoint.json', max_runtime=0.)
        self.assertLess(report['fitness'][0], report['initial_score'])
        self.assertEqual(self.saved_vector(), checkpoint['chromosome'])

    def test_cold_deadline_after_complete_fleet_returns_incumbent(self):
        import wormhole_solver as solver
        improve = solver._improve_route
        count = 0
        def timeout_on_next_fleet(*args, **kwargs):
            nonlocal count
            count += 1
            if count > self.problem.n_ships:
                raise TimeoutError
            return improve(*args, **kwargs)
        with patch.object(solver, '_improve_route', side_effect=timeout_on_next_fleet):
            vector, report = solver.solve(self.problem, restarts=2, attempts=1, progress=lambda _: None)
        self.assertTrue(report['feasible'])
        warm.OfficialEvaluator(self.database).validate(vector, report)

    def test_cli_warm_start_and_resume(self):
        command = [sys.executable, str(ROOT / 'wormhole_solver.py'), '--database', str(self.database)]
        started = subprocess.run(command + ['--initial-solution', str(self.initial), '--output', str(self.output),
                                           '--max-runtime', '0'], capture_output=True, text=True, timeout=30)
        self.assertEqual(started.returncode, 0, started.stdout+started.stderr)
        resumed = subprocess.run(command + ['--resume', str(self.output / 'checkpoint.json'), '--max-runtime', '0'],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(resumed.returncode, 0, resumed.stdout+resumed.stderr)
        self.assertEqual(self.saved_vector(), self.vector)
        self.assertIn('Officially validated', resumed.stdout)


if __name__ == '__main__':
    unittest.main()
