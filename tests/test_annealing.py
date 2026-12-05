"""Acceptance mathematics and separation of the walk from exported incumbents."""

import array
from copy import deepcopy
import importlib.util
import json
import math
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

from lns import RepairWorkspace, annealing_state, energy, metropolis, observe_delta, temperature
from parallel_search import LocalValidator
from test_solver import ROOT, test_directory
from test_lns import segment_problem, MidRandom
from warm_start import WarmSearch, publish, read_checkpoint, digest
from wormhole_solver import Problem, Network, evaluate


def valley():
    edges = [(1, 3, 0., .01), (3, 9, 0., .01),
             (1, 4, 0., .015), (4, 9, 0., .015),
             (1, 5, 0., .005), (5, 9, 0., .005),
             (1, 6, 1.01, .008), (6, 9, 0., .008), (2, 9, 0., .001)]
    edges.sort()
    p = Problem(array.array('i', [e[0] for e in edges]), array.array('i', [e[1] for e in edges]),
                array.array('f', [e[2] for e in edges]), array.array('f', [e[3] for e in edges]),
                [[1], [2]], array.array('f', [0., 0.]), 9, 4, 1.)
    return p, [[[1, i, 9], [2, 9]] for i in (3, 4, 5, 6)]


def make_search(policy='annealing', **config):
    p, fleets = valley()
    options = dict(initial_temperature=1e8, calibrate=False, stagnation_trials=500)
    options.update(config)
    search = WarmSearch(p, Network(p), LocalValidator(), p.encode(fleets[0]),
                        search_mode='lns', operators=['local'], acceptance=policy, annealing=options)
    return search, fleets


def proposal(fleet):
    return [fleet], dict(destroyed_edges=2, ships_repaired=1)


class AnnealingMathTests(unittest.TestCase):
    def test_metropolis_matches_probability_and_handles_extreme_changes(self):
        rng = random.Random(42)
        count = sum(metropolis(2., 2., rng) for _ in range(20000))
        self.assertAlmostEqual(count/20000, math.exp(-1.), delta=.015)
        self.assertTrue(metropolis(-1., 1e-20, rng))
        self.assertFalse(metropolis(1e100, 1e-100, rng))

    def test_all_schedules_cool_and_stay_positive(self):
        for schedule in ('geometric', 'linear', 'logarithmic'):
            state = annealing_state(200., [1], dict(initial_temperature=10., schedule=schedule))
            values = []
            for steps in (0, 10, 100, 100000):
                state['cycle_steps'] = steps
                values.append(temperature(state))
            self.assertEqual(values, sorted(values, reverse=True))
            self.assertTrue(all(math.isfinite(v) and v > 0 for v in values))

    def test_observed_changes_calibrate_temperature_without_resetting_cooling(self):
        state = annealing_state(200., [1], dict(initial_temperature=10.))
        state['cycle_steps'] = 37
        for _ in range(16):
            observe_delta(state, .2)
        self.assertEqual(state['calibrations'], 1)
        self.assertLess(state['base_temperature'], 10.)
        self.assertEqual(state['cycle_steps'], 37)

    def test_invalid_configuration_is_rejected(self):
        for config in (dict(initial_temperature=0.), dict(initial_temperature=math.nan),
                       dict(cooling_rate=1.), dict(schedule='bad'), dict(stagnation_trials=0),
                       dict(violation_penalty=-1.)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                annealing_state(200., [1], config)


class AnnealingSearchTests(unittest.TestCase):
    def test_real_segment_neighborhood_can_propose_higher_variance_routes(self):
        p, paths, alternative = segment_problem(5)
        n = Network(p)
        for a, b in zip(alternative, alternative[1:]):
            p.variances[n.edge(a,b)] = .011
        workspace = RepairWorkspace(n)
        report = evaluate(p, p.encode(paths), n)
        greedy, _ = workspace.repair_segment(paths, report, 0, 5, MidRandom(0), lambda: None)
        expanded, _ = workspace.repair_segment(paths, report, 0, 5, MidRandom(0), lambda: None, exploration=.15)
        self.assertFalse(any(fleet[0] == alternative for fleet in greedy))
        self.assertTrue(any(fleet[0] == alternative for fleet in expanded))

    def test_worse_current_can_escape_valley_without_exporting_it(self):
        search, fleets = make_search()
        original = search.state['chromosome']
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[1])):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], original)
        self.assertEqual(search.state['annealing']['current_chromosome'], search.problem.encode(fleets[1]))
        self.assertEqual(search.state['annealing']['worse_objective_moves'], 1)
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[2])):
            search.step(lambda: None)
        self.assertLess(search.report['fitness'][0], 150.)
        self.assertEqual(search.state['chromosome'], search.problem.encode(fleets[2]))
        self.assertGreater(search.state['operator_stats']['local']['changed_edges'], 0)

    def test_matched_greedy_rejects_the_same_uphill_proposal(self):
        search, fleets = make_search('greedy-expanded')
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[1])):
            search.step(lambda: None)
        self.assertEqual(search.state['annealing']['current_moves'], 0)
        self.assertEqual(search.state['annealing']['current_chromosome'], search.state['chromosome'])
        self.assertIsNot(search.state['annealing']['current_chromosome'], search.state['chromosome'])

    def test_penalized_arrival_violation_is_internal_and_best_stays_feasible(self):
        search, fleets = make_search(violations=True)
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[3])):
            search.step(lambda: None)
        self.assertFalse(search._annealing_report['feasible'])
        self.assertTrue(search.report['feasible'])
        self.assertEqual(search.state['annealing']['infeasible_moves'], 1)
        with test_directory() as folder:
            search.state['initial_solution_path'] = 'fixture.npy'
            publish(folder, search.snapshot(1.), dict(database_sha256='fixture', evaluator_sha256='fixture'))
            from npyio import read_npy
            with (folder/'solution.npy').open('rb') as stream:
                self.assertEqual(read_npy(stream)[0].tolist(), search.problem.encode(fleets[0]))
            checkpoint = read_checkpoint(folder/'checkpoint.json')
            self.assertEqual(checkpoint['annealing']['current_chromosome'], search.problem.encode(fleets[3]))
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[2])):
            search.step(lambda: None)
        self.assertLess(search.report['fitness'][0], 150.)

    def test_feasible_only_policy_rejects_time_violations(self):
        search, fleets = make_search()
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[3])):
            search.step(lambda: None)
        self.assertEqual(search.state['annealing']['infeasible_moves'], 0)
        self.assertEqual(search.state['annealing']['current_moves'], 0)

    def test_invalid_paths_never_enter_the_walk_even_with_penalties(self):
        search, fleets = make_search(violations=True)
        for fleet in ([[[4, 9], [2, 9]]], [[[1, 7, 9], [2, 9]]]):
            with patch.object(RepairWorkspace, 'propose', return_value=(fleet, dict(destroyed_edges=2, ships_repaired=1))):
                search.step(lambda: None)
        self.assertEqual(search.state['annealing']['current_moves'], 0)

    def test_stagnation_reheats_and_periodically_restarts_from_best(self):
        search, fleets = make_search(stagnation_trials=1)
        with patch.object(RepairWorkspace, 'propose', return_value=([], dict(destroyed_edges=0, ships_repaired=0))):
            for _ in range(3):
                search.step(lambda: None)
        self.assertEqual(search.state['annealing']['reheats'], 3)
        self.assertEqual(search.state['annealing']['resets'], 1)
        self.assertEqual(search.state['annealing']['current_chromosome'], search.state['chromosome'])

    def test_resume_restores_current_best_temperature_and_random_stream(self):
        search, fleets = make_search()
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[1])):
            search.step(lambda: None)
        state = json.loads(json.dumps(search.snapshot(1.)))
        resumed = WarmSearch(search.problem, search.network, LocalValidator(), state['chromosome'], state=state)
        with patch.object(RepairWorkspace, 'propose', return_value=proposal(fleets[2])):
            search.step(lambda: None)
            resumed.step(lambda: None)
        self.assertEqual(search.state['annealing'], resumed.state['annealing'])
        self.assertEqual(json.dumps(search.state['rng_state']), json.dumps(resumed.state['rng_state']))
        self.assertEqual(search.state['chromosome'], resumed.state['chromosome'])

    def test_partial_trial_rolls_back_temperature_current_and_best(self):
        search, fleets = make_search()
        before = deepcopy(search.state)
        def stop(*args, **kwargs):
            raise TimeoutError
        with patch.object(RepairWorkspace, 'propose', side_effect=stop), self.assertRaises(TimeoutError):
            search.step(lambda: None)
        for key in ('annealing','chromosome','rng_state','iterations','diagnostics'):
            self.assertEqual(search.state[key], before[key])

    def test_corrupt_current_checkpoint_is_rejected(self):
        search, fleets = make_search()
        state = deepcopy(search.snapshot(0.))
        state['annealing']['current_chromosome'] = [0]
        with self.assertRaises(ValueError):
            WarmSearch(search.problem, search.network, LocalValidator(), state['chromosome'], state=state)

    def test_checkpoint_cannot_hide_a_better_feasible_current(self):
        search, fleets = make_search()
        state = deepcopy(search.snapshot(0.))
        state['annealing']['current_chromosome'] = search.problem.encode(fleets[2])
        with self.assertRaisesRegex(ValueError, 'lost its best'):
            WarmSearch(search.problem, search.network, LocalValidator(), state['chromosome'], state=state)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy','networkx','matplotlib','loguru')),
                     'Official validation dependencies required.')
class OfficialAnnealingTests(unittest.TestCase):
    def fixture(self, folder):
        import numpy as np
        p, fleets = valley()
        database = folder/'fixture.npz'
        np.savez(database, edges=np.array(list(zip(p.sources,p.targets)), dtype=np.int32),
                 meanvar=np.array(list(zip(p.means,p.variances))), origins=np.array(p.origins,dtype=np.int32),
                 delays=np.array(p.delays), destination=np.array(p.destination),
                 jump_limit=np.array(p.jump_limit), window=np.array(p.window))
        return p, fleets, database

    def test_official_best_is_published_while_current_is_infeasible(self):
        import numpy as np
        from official_validation import OfficialEvaluator, SOURCE
        with test_directory() as folder:
            p, fleets, database = self.fixture(folder)
            validator = OfficialEvaluator(database, p.n_ships)
            search = WarmSearch(p,Network(p),validator,p.encode(fleets[0]),acceptance='annealing',
                operators=['local'],annealing=dict(violations=True,initial_temperature=1e8))
            search.state['initial_solution_path'] = 'fixture.npy'
            with patch.object(RepairWorkspace,'propose',return_value=proposal(fleets[3])):
                search.step(lambda: None)
            output = folder/'results'
            output.mkdir()
            publish(output,search.snapshot(1.),dict(database_sha256=digest(database),evaluator_sha256=digest(SOURCE)),search=search)
            x = np.load(output/'solution.npy').tolist()
            validator.validate(x,evaluate(p,x,search.network))
            self.assertEqual(x,p.encode(fleets[0]))
            self.assertFalse(search.snapshot(1.)['report']['annealing']['current_feasible'])
            self.assertTrue(json.loads((output/'report.json').read_text())['official_validated'])

    def test_cli_configuration_and_zero_budget_resume(self):
        import numpy as np
        with test_directory() as folder:
            p, fleets, database = self.fixture(folder)
            initial, output = folder/'input.npy',folder/'run'
            np.save(initial,np.array(p.encode(fleets[0]),dtype=np.int32))
            command = [sys.executable,str(ROOT/'wormhole_solver.py'),'--database',str(database),'--max-runtime','0']
            first = subprocess.run(command+['--initial-solution',str(initial),'--output',str(output),
                '--acceptance','annealing','--initial-temperature','2','--cooling-schedule','linear'],
                capture_output=True,text=True,timeout=30)
            self.assertEqual(first.returncode,0,first.stdout+first.stderr)
            second = subprocess.run(command+['--resume',str(output/'checkpoint.json'),
                '--initial-temperature','5','--cooling-schedule','logarithmic'],capture_output=True,text=True,timeout=30)
            self.assertEqual(second.returncode,0,second.stdout+second.stderr)
            saved = read_checkpoint(output/'checkpoint.json')
            self.assertEqual(saved['acceptance'],'annealing')
            self.assertEqual(saved['annealing']['config']['schedule'],'logarithmic')
            self.assertEqual(saved['annealing']['base_temperature'],5.)
