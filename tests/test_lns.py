import array
from copy import deepcopy
import importlib.util
import json
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

from lns import (OPERATORS, RepairWorkspace, empty_operator_stats, operator_weights,
                 select_operator, route_arrival, arrival_state, select_window)
from official_validation import OfficialEvaluator
from test_solver import ROOT, test_directory
from warm_start import WarmSearch
from wormhole_solver import Problem, Network, evaluate
from parallel_search import LocalValidator


class MidRandom(random.Random):
    def choice(self, values):
        return 0 if 0 in values else values[0]

    def randrange(self, *args):
        return 0

    def uniform(self, a, b):
        return (a+b)/2


def segment_problem(size, sign=1.):
    destination = size+1
    old = list(range(1, destination+1))
    alternative = [1]+list(range(size+2, 2*size+1))+[destination]
    fixed_origin = 2*size+1
    edges = [(a, b, sign*.001, .01) for a, b in zip(old, old[1:])]
    edges += [(a, b, sign*.001, .001) for a, b in zip(alternative, alternative[1:])]
    edges += [(fixed_origin, destination, sign*size*.001, .0001)]
    edges.sort()
    p = Problem(array.array('i', [e[0] for e in edges]), array.array('i', [e[1] for e in edges]),
                array.array('f', [e[2] for e in edges]), array.array('f', [e[3] for e in edges]),
                [[1], [fixed_origin]], array.array('f', [0, 0]), destination, size, .00001)
    return p, [old, [fixed_origin, destination]], alternative


def small_fleet():
    edges = [(1, 3, 0, .02), (1, 5, 0, .001), (2, 4, 0, .02),
             (2, 5, 0, .001), (3, 5, 0, .02), (4, 5, 0, .02)]
    edges.sort()
    p = Problem(array.array('i', [e[0] for e in edges]), array.array('i', [e[1] for e in edges]),
                array.array('f', [e[2] for e in edges]), array.array('f', [e[3] for e in edges]),
                [[1], [2]], array.array('f', [0, 0]), 5, 4, 1.)
    return p, [[1, 3, 5], [2, 4, 5]]


def shifted_fleet():
    # Moving either ship alone cannot improve a feasible fleet. Moving both
    # permits a more expensive first route but lowers the maximum variance.
    edges = [(1, 3, -.3999, .0175), (3, 9, 0., .0175),
             (1, 5, -.5, .015), (5, 9, 0., .015),
             (2, 4, .5999, .01), (4, 9, 0., .01),
             (2, 6, .5, .02), (6, 9, 0., .02)]
    edges.sort()
    p = Problem(array.array('i', [e[0] for e in edges]), array.array('i', [e[1] for e in edges]),
                array.array('f', [e[2] for e in edges]), array.array('f', [e[3] for e in edges]),
                [[1], [2]], array.array('f', [0, 0]), 9, 4, 1.)
    return p, [[1, 5, 9], [2, 6, 9]], [[1, 3, 9], [2, 4, 9]]


class ArrivalWindowTests(unittest.TestCase):
    def test_joint_shift_reuses_routes_and_allows_boundary_cost_increase(self):
        p, paths, alternative = shifted_fleet()
        n = Network(p)
        for mode in ('local', 'lns'):
            search = WarmSearch(p, n, LocalValidator(), p.encode(paths), search_mode=mode,
                                arrival_strategy='adaptive', arrival_centre=.1)
            before = search.report
            bank = search.state['arrival_search']
            RepairWorkspace(n).remember_routes(bank, alternative)
            search.step(lambda: None)
            self.assertEqual(search.report['paths'], alternative)
            self.assertGreater(search.report['ship_variances'][0], before['ship_variances'][0])
            self.assertLess(search.report['fitness'][0], before['fitness'][0])
            self.assertTrue(search.report['feasible'])
            self.assertEqual(search.state['arrival_search']['windows'][0]['accepted'], 1)

    def test_segment_can_repair_into_new_window_with_fleet_cost_ceiling(self):
        p, paths, alternative = shifted_fleet()
        n = Network(p)
        workspace = RepairWorkspace(n)
        report = evaluate(p, p.encode(paths), n)
        fleets, _ = workspace.repair_segment(paths, report, 0, 2, MidRandom(), lambda: None,
                                             bounds=(-.4, .6), cost_ceiling=.04)
        self.assertTrue(any(f[0] == alternative[0] for f in fleets))
        # The original cheaper-only repair cannot generate that boundary move.
        fleets, _ = workspace.repair_segment(paths, report, 0, 2, MidRandom(), lambda: None)
        self.assertFalse(any(f[0] == alternative[0] for f in fleets))

    def test_coarse_coverage_refines_and_cools_down_failures(self):
        p, paths, _ = shifted_fleet()
        report = evaluate(p, p.encode(paths))
        state = arrival_state(p, report)
        rng = random.Random(42)
        centres = []
        for _ in range(40):
            record = select_window(state, p, report, rng)
            centres.append(record['centre'])
            record['visits'] += 1
            record['failures'] += 1
            record['cooldown'] = state['trials']+8
            if abs(record['centre']) < .01:
                record['best_score'] = 390.
            state['trials'] += 1
        self.assertIn(-.5, centres)
        self.assertIn(.5, centres)
        self.assertTrue(any(0 < abs(c) < .01 for c in centres))
        self.assertLessEqual(len(state['windows']), 33)
        far = next(r for r in state['windows'] if r['centre'] == .5)
        self.assertLess(far['visits'], 8)

    def test_interruption_rolls_back_sampler_archive_and_random_state(self):
        p, paths, _ = shifted_fleet()
        search = WarmSearch(p, Network(p), LocalValidator(), p.encode(paths),
                            arrival_strategy='adaptive')
        before = deepcopy(search.state)
        with self.assertRaises(TimeoutError):
            search.step(lambda: (_ for _ in ()).throw(TimeoutError()))
        for key in ('chromosome', 'rng_state', 'arrival_search', 'iterations'):
            self.assertEqual(search.state[key], before[key])

    def test_checkpoint_restores_archive_and_fixed_window(self):
        p, paths, alternative = shifted_fleet()
        n = Network(p)
        search = WarmSearch(p, n, LocalValidator(), p.encode(paths),
                            arrival_strategy='adaptive', arrival_centre=.1)
        RepairWorkspace(n).remember_routes(search.state['arrival_search'], alternative)
        state = json.loads(json.dumps(search.snapshot(0.)))
        resumed = WarmSearch(p, n, LocalValidator(), state['chromosome'], state=state)
        self.assertEqual(resumed.state['arrival_search'], state['arrival_search'])
        resumed.step(lambda: None)
        self.assertEqual(resumed.report['paths'], alternative)
        self.assertNotIn('routes', resumed.snapshot(1.)['report']['arrival_search'])

    def test_far_window_is_screened_without_running_a_beam(self):
        p, paths, _ = shifted_fleet()
        search = WarmSearch(p, Network(p), LocalValidator(), p.encode(paths),
                            arrival_strategy='adaptive', arrival_centre=100.)
        with patch.object(RepairWorkspace, 'repair_segment', side_effect=AssertionError('wasted beam')):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], p.encode(paths))
        self.assertEqual(search.state['arrival_search']['windows'][0]['skipped'], 1)

    def test_corrupt_route_archive_is_rejected_on_resume(self):
        p, paths, alternative = shifted_fleet()
        n = Network(p)
        search = WarmSearch(p, n, LocalValidator(), p.encode(paths), arrival_strategy='adaptive')
        RepairWorkspace(n).remember_routes(search.state['arrival_search'], alternative)
        state = deepcopy(search.snapshot(0.))
        state['arrival_search']['routes'][0][0]['cost'] = 0.
        with self.assertRaisesRegex(ValueError, 'arrival search checkpoint'):
            WarmSearch(p, n, LocalValidator(), state['chromosome'], state=state)

    def test_per_window_timeout_keeps_fleet_and_records_failed_probe(self):
        from lns import WindowTimeout
        p, paths, _ = shifted_fleet()
        search = WarmSearch(p, Network(p), LocalValidator(), p.encode(paths), arrival_strategy='adaptive')
        with patch('lns._improve_route', side_effect=WindowTimeout):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], p.encode(paths))
        record = search.state['arrival_search']['windows'][0]
        self.assertEqual(record['timeouts'], 1)
        self.assertEqual(record['failures'], 1)


class RepairTests(unittest.TestCase):
    def test_reconstructs_3_5_10_and_20_edge_segments(self):
        for size in (3, 5, 10, 20):
            with self.subTest(size=size):
                p, paths, alternative = segment_problem(size)
                n = Network(p)
                workspace = RepairWorkspace(n, beam_width=8)
                report = evaluate(p, p.encode(paths), n)
                fleets, info = workspace.repair_segment(paths, report, 0, size, MidRandom(4), lambda: None)
                self.assertTrue(fleets)
                self.assertEqual(info['destroyed_edges'], size)
                self.assertTrue(any(fleet[0] == alternative for fleet in fleets))
                for fleet in fleets:
                    result = evaluate(p, p.encode(fleet), n)
                    self.assertTrue(result['feasible'])
                    self.assertLess(result['fitness'][0], report['fitness'][0])
                    self.assertLessEqual(len(fleet[0])-1, p.jump_limit)
                    self.assertEqual(fleet[1], paths[1])
                self.assertEqual(paths[0], list(range(1, size+2)))

    def test_backward_labels_preserve_negative_directed_edge_means(self):
        p, paths, alternative = segment_problem(10, sign=-1.)
        n = Network(p)
        report = evaluate(p, p.encode(paths), n)
        fleets, _ = RepairWorkspace(n, 8).repair_segment(paths, report, 0, 10, MidRandom(), lambda: None)
        self.assertTrue(any(f[0] == alternative for f in fleets))
        self.assertTrue(all(evaluate(p, p.encode(f), n)['feasible'] for f in fleets))

    def test_whole_route_reconstruction_can_replace_all_waypoints(self):
        p, paths, alternative = segment_problem(10)
        n = Network(p)
        report = evaluate(p, p.encode(paths), n)
        fleets, info = RepairWorkspace(n).repair_whole(paths, report, 0, random.Random(4), lambda: None)
        self.assertEqual(fleets[0][0], alternative)
        self.assertEqual(info, dict(destroyed_edges=10, ships_repaired=1))
        self.assertTrue(evaluate(p, p.encode(fleets[0]), n)['feasible'])

    def test_whole_route_can_select_a_different_allowed_origin(self):
        p, paths = small_fleet()
        p.origins[0] = [1, 3]
        n = Network(p)
        p.variances[n.edge(3, 5)] = .0001
        report = evaluate(p, p.encode(paths), n)
        fleets, _ = RepairWorkspace(n).repair_whole(paths, report, 0, random.Random(4), lambda: None)
        self.assertEqual(fleets[0][0], [3, 5])
        self.assertTrue(evaluate(p, p.encode(fleets[0]), n)['feasible'])

    def test_multi_ship_repair_is_a_single_fleet_proposal(self):
        p, paths = small_fleet()
        n = Network(p)
        report = evaluate(p, p.encode(paths), n)
        fleets, info = RepairWorkspace(n).repair_multi(paths, report, 0, random.Random(5), lambda: None)
        self.assertEqual(info['ships_repaired'], 2)
        self.assertEqual(fleets[0], [[1, 5], [2, 5]])
        self.assertTrue(evaluate(p, p.encode(fleets[0]), n)['feasible'])
        self.assertEqual(paths, [[1, 3, 5], [2, 4, 5]])

    def test_repair_refuses_segment_larger_than_route(self):
        p, paths = small_fleet()
        n = Network(p)
        fleets, info = RepairWorkspace(n).repair_segment(paths, evaluate(p, p.encode(paths), n),
                                                        0, 20, random.Random(), lambda: None)
        self.assertEqual(fleets, [])
        self.assertEqual(info['destroyed_edges'], 0)

    def test_suffix_cache_key_accounts_for_reserved_nodes(self):
        p, _ = small_fleet()
        n = Network(p)
        workspace = RepairWorkspace(n)
        blocked = [False]*(p.n_nodes+1)
        first = workspace.suffixes(blocked, lambda: None)
        self.assertIs(first, workspace.suffixes(blocked, lambda: None))
        blocked[1] = True
        second = workspace.suffixes(blocked, lambda: None)
        self.assertIsNot(first, second)
        self.assertEqual(second[0][1], -1)

    def test_adaptation_rewards_success_and_explores_untried_operators(self):
        stats = {name: empty_operator_stats() for name in OPERATORS}
        rng = random.Random(42)
        self.assertEqual(select_operator(stats, OPERATORS, rng), 'local')
        for name in OPERATORS:
            self.assertEqual(select_operator(stats, OPERATORS, rng), name)
            stats[name]['calls'] = 1
        before = operator_weights(stats, OPERATORS)
        stats['segment-20']['reward'] = 20.
        after = operator_weights(stats, OPERATORS)
        self.assertGreater(after['segment-20'], before['segment-20'])
        for name in OPERATORS:
            stats[name]['seconds'] = 1000000.
        self.assertEqual(after, operator_weights(stats, OPERATORS))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'networkx', 'matplotlib', 'loguru')),
                     'Official validation dependencies required.')
class LNSIntegrationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.context = test_directory()
        self.directory = self.context.__enter__()
        self.p, self.paths = small_fleet()
        self.database = self.directory / 'fixture.npz'
        np.savez(self.database, edges=np.array(list(zip(self.p.sources, self.p.targets)), dtype=np.int32),
                 meanvar=np.array(list(zip(self.p.means, self.p.variances))),
                 origins=np.array(self.p.origins, dtype=np.int32), delays=np.array(self.p.delays),
                 destination=np.array(self.p.destination), jump_limit=np.array(self.p.jump_limit), window=np.array(self.p.window))
        self.validator = OfficialEvaluator(self.database, n_ships=2)
        self.network = Network(self.p)

    def tearDown(self):
        self.context.__exit__(None, None, None)

    def search(self, operators=None):
        return WarmSearch(self.p, self.network, self.validator, self.p.encode(self.paths),
                          search_mode='lns', operators=operators)

    def test_joint_arrival_improvement_is_accepted_by_official_evaluator(self):
        import numpy as np
        p, paths, alternative = shifted_fleet()
        np.savez(self.database, edges=np.array(list(zip(p.sources, p.targets)), dtype=np.int32),
                 meanvar=np.array(list(zip(p.means, p.variances))), origins=np.array(p.origins, dtype=np.int32),
                 delays=np.array(p.delays), destination=np.array(p.destination),
                 jump_limit=np.array(p.jump_limit), window=np.array(p.window))
        validator = OfficialEvaluator(self.database, n_ships=2)
        search = WarmSearch(p, Network(p), validator, p.encode(paths), search_mode='lns',
                            arrival_strategy='adaptive', arrival_centre=.1)
        RepairWorkspace(search.network).remember_routes(search.state['arrival_search'], alternative)
        search.step(lambda: None)
        self.assertEqual(search.report['paths'], alternative)
        self.assertLess(search.report['fitness'][0], 400.)
        validator.validate(search.state['chromosome'], search.report)

    def test_all_operators_supported_and_incumbent_remains_officially_feasible(self):
        for name in OPERATORS:
            with self.subTest(operator=name):
                search = self.search([name])
                score = search.report['fitness'][0]
                search.step(lambda: None)
                self.assertLessEqual(search.report['fitness'][0], score)
                self.validator.validate(search.state['chromosome'], search.report)
                self.assertEqual(sum(s['calls'] for s in search.state['operator_stats'].values()), 1)

    def test_multi_ship_move_can_reduce_tied_maxima_together(self):
        search = self.search(['multi-ship'])
        score = search.report['fitness'][0]
        search.step(lambda: None)
        self.assertLess(search.report['fitness'][0], score)
        stat = search.state['operator_stats']['multi-ship']
        self.assertEqual(stat['accepted'], 1)
        self.assertEqual(stat['primary'], 1)
        self.assertEqual(stat['ships_repaired'], 2)
        self.assertGreater(stat['reward'], 0)

    def test_failed_multi_repair_never_commits_half_a_fleet(self):
        search = self.search(['multi-ship'])
        before = search.state['chromosome'].copy()
        with patch.object(RepairWorkspace, '_whole', side_effect=[[1, 5], None]):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], before)
        self.assertEqual(search.state['operator_stats']['multi-ship']['failed_repairs'], 1)

    def test_invalid_fleet_is_rejected(self):
        search = self.search(['local'])
        before = search.state['chromosome'].copy()
        with patch.object(RepairWorkspace, 'propose', return_value=(
                [[[1, 4, 5], [2, 4, 5]]], dict(destroyed_edges=2, ships_repaired=1))):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], before)
        self.assertEqual(search.state['operator_stats']['local']['invalid_rejected'], 1)

    def test_arrival_infeasible_fleet_is_rejected_by_both_evaluators(self):
        # Configure the same test edge in both graph representations.
        self.p.means[self.network.edge(1, 5)] = 2.
        self.validator.udp.network[1][5]['m'] = self.validator.np.float32(2.)
        search = self.search(['local'])
        before = search.state['chromosome'].copy()
        fleet = [[1, 5], [2, 4, 5]]
        bad = evaluate(self.p, self.p.encode(fleet), self.network)
        with self.assertRaisesRegex(ValueError, 'Official evaluator rejected'):
            self.validator.validate(self.p.encode(fleet), bad)
        with patch.object(RepairWorkspace, 'propose', return_value=(
                [fleet], dict(destroyed_edges=2, ships_repaired=1))):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], before)
        self.assertEqual(search.state['operator_stats']['local']['arrival_rejected'], 1)

    def test_interrupt_retains_routes_rng_and_adaptation_decisions(self):
        search = self.search(['whole-route'])
        before = deepcopy(search.state)
        with self.assertRaises(TimeoutError):
            search.step(lambda: (_ for _ in ()).throw(TimeoutError()))
        for key in ('chromosome', 'rng_state', 'iterations', 'ship_selections', 'diagnostics'):
            self.assertEqual(search.state[key], before[key])
        stats = search.state['operator_stats']['whole-route']
        self.assertEqual(stats['timeouts'], 1)
        self.assertEqual(stats['calls'], 0)
        self.assertEqual(stats['reward'], 0.)

    def test_checkpoint_restores_operator_selection_and_random_stream(self):
        search = self.search()
        for _ in range(10):
            search.step(lambda: None)
        saved = json.loads(json.dumps(search.snapshot(1.)))
        resumed = WarmSearch(self.p, self.network, self.validator, saved['chromosome'], state=saved)
        for _ in range(10):
            search.step(lambda: None)
            resumed.step(lambda: None)
        self.assertEqual(search.state['chromosome'], resumed.state['chromosome'])
        self.assertEqual(json.dumps(search.state['rng_state']), json.dumps(resumed.state['rng_state']))
        for name in OPERATORS:
            first, second = search.state['operator_stats'][name].copy(), resumed.state['operator_stats'][name].copy()
            first.pop('seconds'); second.pop('seconds')
            self.assertEqual(first, second)
        self.assertEqual(search.snapshot(2.)['report']['search_mode'], 'lns')

    def test_cli_saves_and_resumes_lns_mode_and_operator_configuration(self):
        from npyio import write_vector
        initial = self.directory / 'initial.npy'
        output = self.directory / 'first'
        resumed = self.directory / 'resumed'
        write_vector(initial, self.p.encode(self.paths))
        command = [sys.executable, str(ROOT / 'wormhole_solver.py'), '--database', str(self.database), '--max-runtime', '0']
        first = subprocess.run(command + ['--initial-solution', str(initial), '--output', str(output),
            '--search-mode', 'lns', '--lns-operators', 'whole-route', 'multi-ship'],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(first.returncode, 0, first.stdout+first.stderr)
        second = subprocess.run(command + ['--resume', str(output / 'checkpoint.json'), '--output', str(resumed)],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(second.returncode, 0, second.stdout+second.stderr)
        saved = json.loads((resumed / 'checkpoint.json').read_text())
        self.assertEqual(saved['search_mode'], 'lns')
        self.assertEqual(saved['lns_operators'], ['whole-route', 'multi-ship'])
        self.assertTrue(saved['report']['official_validated'])

    def test_corrupt_operator_statistics_are_rejected(self):
        search = self.search()
        saved = search.snapshot(0.)
        saved['operator_stats']['local']['reward'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'statistics'):
            WarmSearch(self.p, self.network, self.validator, saved['chromosome'], state=saved)

    def test_operator_list_cannot_be_silently_ignored_in_local_mode(self):
        with self.assertRaisesRegex(ValueError, 'LNS mode'):
            WarmSearch(self.p, self.network, self.validator, self.p.encode(self.paths),
                       search_mode='local', operators=['local'])

    def test_atomic_export_retries_transient_windows_lock_without_truncating_target(self):
        import warm_start as warm
        target = self.directory / 'atomic.json'
        warm.atomic_json(target, {'version': 1})
        replace = warm.os.replace
        calls = 0
        def transient(source, destination):
            nonlocal calls
            calls += 1
            if calls < 3:
                self.assertEqual(json.loads(target.read_text()), {'version': 1})
                error = PermissionError('simulated Windows sharing violation')
                error.winerror = 32
                raise error
            replace(source, destination)
        with patch.object(warm.os, 'replace', side_effect=transient), patch.object(warm.time, 'sleep') as sleep:
            warm.atomic_json(target, {'version': 2})
        self.assertEqual(json.loads(target.read_text()), {'version': 2})
        self.assertEqual(calls, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_permanent_windows_lock_leaves_previous_export_intact(self):
        import warm_start as warm
        target = self.directory / 'atomic.json'
        warm.atomic_json(target, {'version': 1})
        error = PermissionError('permanent lock')
        error.winerror = 5
        with patch.object(warm.os, 'replace', side_effect=error), patch.object(warm.time, 'sleep'):
            with self.assertRaises(PermissionError):
                warm.atomic_json(target, {'version': 2})
        self.assertEqual(json.loads(target.read_text()), {'version': 1})
        self.assertEqual(list(self.directory.glob('*.tmp')), [])

    def test_operator_configuration_validation(self):
        for operators in ([], ['unknown'], ['local', 'local']):
            with self.subTest(operators=operators), self.assertRaises(ValueError):
                self.search(operators)
