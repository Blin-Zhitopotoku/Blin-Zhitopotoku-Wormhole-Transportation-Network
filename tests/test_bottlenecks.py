import importlib.util
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from bottlenecks import bottleneck_ships, select_ship
from test_solver import ROOT, test_directory
from official_validation import OfficialEvaluator
from warm_start import WarmSearch
from wormhole_solver import Problem, Network


class SelectionTests(unittest.TestCase):
    def test_near_and_exact_ties_are_included(self):
        self.assertEqual(bottleneck_ships([10., 10., 9.6, 9.4]), [0, 1, 2])
        self.assertEqual(bottleneck_ships([0., 0.]), [0, 1])

    def test_ninety_percent_focus_and_no_near_tie_starvation(self):
        variances = [10., 9.8]+[1.]*10
        counts = [0]*12
        for iteration in range(200):
            counts[select_ship(variances, counts, iteration)] += 1
        self.assertEqual(sum(counts[:2]), 180)
        self.assertLessEqual(abs(counts[0]-counts[1]), 1)
        self.assertTrue(all(count > 0 for count in counts))

    def test_legacy_scheduler_is_uniform(self):
        counts = [0]*12
        for iteration in range(120):
            counts[select_ship(list(range(12)), counts, iteration, 'round-robin')] += 1
        self.assertEqual(counts, [10]*12)

    def test_paired_sign_test_handles_ties_without_false_significance(self):
        from benchmark_bottlenecks import paired_sign_pvalue
        self.assertEqual(paired_sign_pvalue([0.]*10), 1.)
        self.assertEqual(paired_sign_pvalue([-1.]*10), 2/1024)
        self.assertEqual(paired_sign_pvalue([-1., 1.]), 1.)

    def test_rank_does_not_trade_primary_objective_for_secondary_gain(self):
        before = dict(fitness=[100., 0, 0, 0], ship_variances=[.01, .009])
        worse = dict(fitness=[101., 0, 0, 0], ship_variances=[.0101, 0.])
        plateau = dict(fitness=[100., 0, 0, 0], ship_variances=[.01, .008])
        self.assertLess(WarmSearch.rank(before), WarmSearch.rank(worse))
        self.assertLess(WarmSearch.rank(plateau), WarmSearch.rank(before))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'networkx', 'matplotlib', 'loguru')),
                     'Official evaluator dependencies required.')
class FleetTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.context = test_directory()
        self.directory = self.context.__enter__()
        self.database = self.directory / 'fixture.npz'
        self.edges = [[1, 2], [1, 13], [1, 14], [14, 13],
                      [2, 13], [2, 15], [15, 13]] + [[i, 13] for i in range(3, 13)]
        self.mv = [[0, .0001], [0, .01], [0, .02], [0, .02],
                   [0, .01], [0, .02], [0, .02]] + [[0, .001]]*10
        self.np = np
        self.save_database()
        self.paths = [[1, 14, 13], [2, 15, 13]] + [[i, 13] for i in range(3, 13)]

    def save_database(self):
        np = self.np
        np.savez(self.database, edges=np.array(self.edges, dtype=np.int32), meanvar=np.array(self.mv),
                 origins=np.arange(1, 13, dtype=np.int32).reshape(12, 1), delays=np.zeros(12),
                 destination=np.array(13), jump_limit=np.array(5), window=np.array(1.))
        self.problem = Problem.load(self.database)
        self.network = Network(self.problem)
        self.validator = OfficialEvaluator(self.database)

    def tearDown(self):
        self.context.__exit__(None, None, None)

    def search(self, **kwargs):
        return WarmSearch(self.problem, self.network, self.validator,
                          self.problem.encode(self.paths), **kwargs)

    def test_official_objective_is_maximum_and_plateau_move_unlocks_tie(self):
        search = self.search()
        start = search.report['fitness'][0]
        self.assertEqual(start, 10000*max(search.report['ship_variances']))
        search.step(lambda: None)
        self.assertEqual(search.report['fitness'][0], start)
        self.assertEqual(search.state['diagnostics']['accepted_plateau'], 1)
        self.assertEqual(search.report['paths'][0], [1, 13])
        search.step(lambda: None)
        self.assertLess(search.report['fitness'][0], start)
        self.assertEqual(search.report['fitness'][0], 10000*max(search.report['ship_variances']))
        self.assertEqual(search.state['diagnostics']['accepted_primary'], 1)

    def test_complete_fleet_rejects_individually_cheaper_but_shared_route(self):
        search = self.search()
        original = search.state['chromosome'].copy()
        with patch('warm_start._improve_route', return_value=[1, 2, 13]):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], original)
        d = search.state['diagnostics']
        self.assertEqual(d['accepted'], 0)
        self.assertEqual(d['individual_improvements_without_global_gain'], 1)

    def test_arrival_rejection_is_counted_and_incumbent_is_preserved(self):
        self.mv[1][0] = 2.
        self.save_database()
        search = self.search()
        original = search.state['chromosome'].copy()
        with patch('warm_start._improve_route', return_value=[1, 13]):
            search.step(lambda: None)
        self.assertEqual(search.state['chromosome'], original)
        self.assertEqual(search.state['diagnostics']['arrival_rejected'], 1)
        self.assertEqual(search.state['diagnostics']['individual_improvements_arrival_rejected'], 1)

    def test_schedule_diagnostics_and_rng_resume_as_one_state(self):
        search = self.search()
        for _ in range(17):
            search.step(lambda: None)
        snapshot = json.loads(json.dumps(search.snapshot(1.)))
        resumed = WarmSearch(self.problem, self.network, self.validator,
                             snapshot['chromosome'], state=snapshot)
        for _ in range(13):
            search.step(lambda: None)
            resumed.step(lambda: None)
        for key in ('ship_policy', 'ship_selections', 'ship_acceptances', 'diagnostics', 'objective_ship_counts'):
            self.assertEqual(search.state[key], resumed.state[key])
        self.assertEqual(json.dumps(search.state['rng_state']), json.dumps(resumed.state['rng_state']))
        self.assertEqual(search.state['chromosome'], resumed.state['chromosome'])
        d = search.state['diagnostics']
        self.assertEqual(d['generated'], d['accepted']+d['rejected'])
        self.assertEqual(d['rejected'], d['arrival_rejected']+d['path_rejected']+d['unchanged']+d['rejected_other'])

    def test_legacy_checkpoint_policy_can_be_migrated_explicitly(self):
        search = self.search()
        snapshot = search.snapshot(0.)
        del snapshot['ship_policy']
        legacy = WarmSearch(self.problem, self.network, self.validator,
                            snapshot['chromosome'], state=snapshot)
        migrated = WarmSearch(self.problem, self.network, self.validator,
                              snapshot['chromosome'], state=snapshot, policy='bottleneck')
        self.assertEqual(legacy.state['ship_policy'], 'round-robin')
        self.assertEqual(migrated.state['ship_policy'], 'bottleneck')

    def test_cli_policy_override_and_checkpoint_migration(self):
        from npyio import write_vector
        initial = self.directory / 'initial.npy'
        write_vector(initial, self.problem.encode(self.paths))
        output = self.directory / 'legacy'
        migrated = self.directory / 'migrated'
        command = [sys.executable, str(ROOT / 'wormhole_solver.py'), '--database', str(self.database), '--max-runtime', '0']
        first = subprocess.run(command + ['--initial-solution', str(initial), '--output', str(output),
                                           '--ship-policy', 'round-robin'], capture_output=True, text=True, timeout=30)
        self.assertEqual(first.returncode, 0, first.stdout+first.stderr)
        second = subprocess.run(command + ['--resume', str(output / 'checkpoint.json'), '--output', str(migrated),
                                            '--ship-policy', 'bottleneck'], capture_output=True, text=True, timeout=30)
        self.assertEqual(second.returncode, 0, second.stdout+second.stderr)
        self.assertEqual(json.loads((output / 'checkpoint.json').read_text())['ship_policy'], 'round-robin')
        self.assertEqual(json.loads((migrated / 'checkpoint.json').read_text())['ship_policy'], 'bottleneck')
        self.assertTrue(json.loads((migrated / 'report.json').read_text())['official_validated'])

    def test_edge_audit_uses_official_costs_and_terminal_sharing(self):
        from benchmark_bottlenecks import ship_metrics
        rows = ship_metrics(self.problem, self.network, self.validator, self.problem.encode(self.paths))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertEqual(row['shared_nodes_including_destination'], 1)
            self.assertEqual(row['shared_nodes_excluding_destination'], 0)
            self.assertEqual(row['repeat_visits'], 0)
            self.assertEqual(row['variance_before_penalties'], row['variance_after_penalties'])
            self.assertEqual(row['top_ten_percent'], 100.)

    def test_budget_interrupt_does_not_partially_commit_scheduler(self):
        search = self.search()
        before = json.dumps(search.state)
        with self.assertRaises(TimeoutError):
            search.step(lambda: (_ for _ in ()).throw(TimeoutError()))
        self.assertEqual(json.dumps(search.state), before)
