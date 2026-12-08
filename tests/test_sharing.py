"""Chronological sharing costs, incremental interactions and LNS acceptance."""

import array
from copy import deepcopy
import importlib.util
import random
import unittest
from unittest.mock import patch

from incremental_evaluation import FleetEvaluator
from lns import RepairWorkspace
from official_validation import OfficialEvaluator
from parallel_search import LocalValidator
from test_solver import test_directory
from warm_start import WarmSearch
from wormhole_solver import Network, Problem, evaluate, f32


def problem(edges, origins, delays, destination=9, jumps=16, window=1.):
    edges = sorted(edges)
    return Problem(*(array.array(dtype, [e[i] for e in edges])
                     for i, dtype in enumerate(('i', 'i', 'f', 'f'))),
                   origins, array.array('f', delays), destination, jumps, window)


def sharing_fixture(harmful=False):
    p = problem([(1, 4, 0, .02), (4, 9, 0, .02), (1, 5, 0, .001),
                 (2, 5, 0, .001), (5, 9, 0, .01 if harmful else .0001)],
                [[1], [2]], [0, .2])
    return p, [[1, 4, 9], [2, 5, 9]]


class SharingEvaluationTests(unittest.TestCase):
    def test_three_ships_use_source_visit_rank_not_edge_use_count(self):
        p = problem([(1, 4, 0, .001), (2, 4, 0, .001), (3, 4, 0, .001),
                     (4, 9, 0, .001), (4, 5, 0, .002), (5, 9, 0, .001)],
                    [[1], [2], [3]], [-.2, 0, .2])
        paths = [[1, 4, 9], [2, 4, 5, 9], [3, 4, 9]]
        report = evaluate(p, p.encode(paths))
        v = p.variances
        n = Network(p)
        self.assertEqual(report['ship_variances'], [
            v[n.edge(1, 4)]+v[n.edge(4, 9)],
            v[n.edge(2, 4)]+f32(10*v[n.edge(4, 5)])+v[n.edge(5, 9)],
            v[n.edge(3, 4)]+f32(100*v[n.edge(4, 9)])])
        self.assertTrue(report['feasible'])

    def test_negative_time_repeat_can_penalize_an_earlier_route_step(self):
        p = problem([(1, 2, -.5, .002), (2, 1, .1, .003), (1, 9, .4, .004)],
                    [[1]], [.4])
        n = Network(p)
        report = evaluate(p, p.encode([[1, 2, 1, 9]]), n)
        # The second route visit to node 1 occurs first in chronological time.
        self.assertEqual(report['ship_variances'], [f32(10*p.variances[n.edge(1, 2)])
                         +p.variances[n.edge(2, 1)]+p.variances[n.edge(1, 9)]])

    def test_ties_are_stable_and_multiplier_is_exponential_then_capped(self):
        p = problem([(1, 9, 0, .003)], [[1]]*12, [0]*12)
        report = evaluate(p, p.encode([[1, 9]]*12))
        expected = [f32(p.variances[0]*10**min(i, 10)) for i in range(12)]
        self.assertEqual(report['ship_variances'], expected)
        self.assertEqual(expected[10], expected[11])
        self.assertGreater(expected[10], 1e6)  # The variance itself is not capped.

    def test_inserting_and_removing_visit_reprices_two_unchanged_ships(self):
        p = problem([(1, 4, .2, .001), (1, 9, 0, .08), (2, 4, 0, .001),
                     (3, 4, 0, .001), (4, 9, 0, .003)],
                    [[1], [2], [3]], [-.4, 0, .2])
        n = Network(p)
        engine = FleetEvaluator(p, n)
        paths = [[1, 9], [2, 4, 9], [3, 4, 9]]
        base = evaluate(p, p.encode(paths), n)
        before = deepcopy(base)
        fleet = [[1, 4, 9], *paths[1:]]
        result = engine.evaluate(fleet, base)
        self.assertEqual(result, evaluate(p, p.encode(fleet), n))
        for ship in (1, 2):
            self.assertGreater(result['ship_variances'][ship], base['ship_variances'][ship])
            self.assertEqual(result['arrivals'][ship], base['arrivals'][ship])
        self.assertNotEqual(result['arrivals'][0], base['arrivals'][0])
        self.assertGreater(result['fitness'][0], base['fitness'][0])
        self.assertEqual(engine.evaluate(paths, result), base)
        self.assertEqual(base, before)

    def test_same_node_different_departures_tied_repeats_use_jump_order(self):
        p = problem([(1, 2, 0, .002), (2, 1, 0, .003), (1, 9, 0, .004)],
                    [[1]], [0])
        n = Network(p)
        result = evaluate(p, p.encode([[1, 2, 1, 9]]), n)
        self.assertEqual(result['ship_variances'][0], p.variances[n.edge(1, 2)]
                         +p.variances[n.edge(2, 1)]+f32(10*p.variances[n.edge(1, 9)]))

    def test_time_shift_reorders_visits_at_a_preserved_downstream_node(self):
        p = problem([(1, 5, .4, .001), (1, 6, -.4, .001), (5, 4, 0, .001),
                     (6, 4, 0, .001), (2, 4, 0, .001), (3, 4, 0, .001), (4, 9, 0, .002)],
                    [[1], [2], [3]], [0, -.1, .1])
        n = Network(p)
        paths = [[1, 5, 4, 9], [2, 4, 9], [3, 4, 9]]
        base = evaluate(p, p.encode(paths), n)
        fleet = [[1, 6, 4, 9], *paths[1:]]
        result = FleetEvaluator(p, n).evaluate(fleet, base)
        self.assertEqual(result, evaluate(p, p.encode(fleet), n))
        self.assertLess(result['ship_variances'][0], base['ship_variances'][0])
        for ship in (1, 2):
            self.assertGreater(result['ship_variances'][ship], base['ship_variances'][ship])
        self.assertNotEqual(result['arrivals'][0], base['arrivals'][0])


class SharingAcceptanceTests(unittest.TestCase):
    def search(self, harmful=False):
        p, paths = sharing_fixture(harmful)
        return WarmSearch(p, Network(p), LocalValidator(), p.encode(paths),
                          search_mode='lns', operators=['local'])

    @staticmethod
    def propose_shared(search):
        fleet = [[1, 5, 9], [2, 5, 9]]
        with patch.object(RepairWorkspace, 'propose', return_value=(
                [fleet], dict(destroyed_edges=2, ships_repaired=1))):
            search.step(lambda: None)

    def test_sharing_reduces_fleet_maximum_and_updates_unchanged_ship(self):
        search = self.search()
        before = deepcopy(search.report)
        self.propose_shared(search)
        self.assertEqual(search.report['paths'], [[1, 5, 9], [2, 5, 9]])
        self.assertLess(search.report['fitness'][0], before['fitness'][0])
        self.assertGreater(search.report['ship_variances'][1], before['ship_variances'][1])
        self.assertEqual(search.report['arrivals'], before['arrivals'])
        self.assertEqual(search.state['operator_stats']['local']['primary'], 1)

    def test_move_that_improves_selected_ship_but_harms_fleet_is_rejected(self):
        search = self.search(harmful=True)
        before = deepcopy(search.report)
        fleet = [[1, 5, 9], [2, 5, 9]]
        bad = search.candidate_report(fleet)
        self.assertLess(bad['ship_variances'][0], before['ship_variances'][0])
        self.assertGreater(bad['fitness'][0], before['fitness'][0])
        self.propose_shared(search)
        self.assertEqual(search.report, before)
        self.assertEqual(search.state['operator_stats']['local']['accepted'], 0)

    def test_sharing_checks_origins_edges_jump_limits_and_arrival_window(self):
        search = self.search()
        search.problem.jump_limit = 2
        good = [[1, 5, 9], [2, 5, 9]]
        fleets = [
            [[2, 5, 9], [2, 5, 9]],  # Wrong origin, even though edges exist.
            [[1, 2, 9], [2, 5, 9]],  # Missing directed edges.
            [[1, 4, 5, 9], [2, 5, 9]],  # Too many jumps: never truncate.
            good,
        ]
        with patch.object(RepairWorkspace, 'propose', return_value=(
                fleets, dict(destroyed_edges=2, ships_repaired=1))):
            search.step(lambda: None)
        self.assertEqual(search.report['paths'], good)
        self.assertEqual(search.state['operator_stats']['local']['invalid_rejected'], 3)
        search = self.search()
        edge = search.network.edge(1, 5)
        search.problem.means[edge] = 2.
        with patch.object(RepairWorkspace, 'propose', return_value=(
                [good], dict(destroyed_edges=2, ships_repaired=1))):
            search.step(lambda: None)
        self.assertEqual(search.state['operator_stats']['local']['arrival_rejected'], 1)
        self.assertEqual(search.report['paths'][0], [1, 4, 9])


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'networkx', 'matplotlib', 'loguru')),
                     'Official validation dependencies required.')
class OfficialSharingTests(unittest.TestCase):
    def validator(self, directory, p):
        import numpy as np
        database = directory / 'sharing.npz'
        np.savez(database, edges=np.array(list(zip(p.sources, p.targets)), dtype=np.int32),
                 meanvar=np.array(list(zip(p.means, p.variances))), origins=np.array(p.origins),
                 delays=np.array(p.delays), destination=np.array(p.destination),
                 jump_limit=np.array(p.jump_limit), window=np.array(p.window))
        return OfficialEvaluator(database, p.n_ships)

    def compare(self, p, validator, paths, engine, base):
        import numpy as np
        n = engine.n
        x = p.encode(paths)
        reference = evaluate(p, x, n)
        self.assertEqual(engine.evaluate(paths, base), reference)
        np.testing.assert_array_equal(reference['fitness'], validator.udp.fitness(np.array(x)))
        np.testing.assert_array_equal(reference['ship_variances'], validator.udp._accumulate_variances(paths))
        np.testing.assert_array_equal(reference['arrivals'], validator.udp._compute_arrival_gaps(paths)[1])
        return reference

    def test_official_accepts_sharing_improvement_and_rejects_arrival_violation(self):
        p, paths = sharing_fixture()
        with test_directory() as directory:
            validator = self.validator(directory, p)
            search = WarmSearch(p, Network(p), validator, p.encode(paths), search_mode='lns', operators=['local'])
            SharingAcceptanceTests.propose_shared(search)
            self.assertEqual(search.report['paths'][0], [1, 5, 9])
            validator.validate(search.state['chromosome'], search.report)
            p.means[search.network.edge(1, 5)] = 2.
            validator.udp.network[1][5]['m'] = validator.np.float32(2.)
            bad = evaluate(p, search.state['chromosome'], search.network)
            with self.assertRaisesRegex(ValueError, 'Official evaluator rejected'):
                validator.validate(search.state['chromosome'], bad)

    def test_random_multi_ship_changes_revisits_signed_times_and_destination_visits(self):
        rng = random.Random(701)
        edges = [(a, b, rng.choice([0., 0., -.1, .1, .02]), rng.uniform(.0001, .01))
                 for a in range(1, 7) for b in range(1, 7) if a != b]
        p = problem(edges, [[1], [2], [3]], [0, .1, -.1], destination=6, jumps=24)
        n = Network(p)
        engine = FleetEvaluator(p, n)
        paths = [[1, 6], [2, 6], [3, 6]]
        base = evaluate(p, p.encode(paths), n)
        with test_directory() as directory:
            validator = self.validator(directory, p)
            for trial in range(120):
                fleet = deepcopy(paths)
                for ship in rng.sample(range(3), rng.choice((1, 2, 3))):
                    route = [p.origins[ship][0]]
                    for _ in range(rng.randrange(18)):
                        route.append(rng.choice([v for v in range(1, 7) if v != route[-1]]))
                    if route[-1] != 6:
                        route.append(6)
                    fleet[ship] = route
                result = self.compare(p, validator, fleet, engine, base)
                if trial % 7 == 0:
                    paths, base = fleet, result

    def test_official_stable_ties_and_cap_with_many_shared_visits(self):
        p = problem([(1, 2, 0, .002), (2, 1, 0, .003), (1, 9, 0, .004)],
                    [[1]]*12, [0]*12, jumps=32)
        n = Network(p)
        engine = FleetEvaluator(p, n)
        paths = [[1, 9]]*12
        base = evaluate(p, p.encode(paths), n)
        with test_directory() as directory:
            validator = self.validator(directory, p)
            for cycles in (0, 1, 12):
                fleet = [[1]+[2, 1]*cycles+[9], *paths[1:]]
                self.compare(p, validator, fleet, engine, base)

    def test_workers_preserve_official_shared_incumbent_on_resume(self):
        from npyio import write_vector
        from warm_start import run_warm_start
        p, paths = sharing_fixture()
        paths[0] = [1, 5, 9]
        with test_directory() as directory:
            self.validator(directory, p)
            initial = directory / 'initial.npy'
            write_vector(initial, p.encode(paths))
            options = dict(max_runtime=20., max_iterations=8, progress=lambda _: None,
                           graph_cache=directory / 'cache')
            report = run_warm_start(directory / 'sharing.npz', directory / 'first',
                initial_solution=initial, search_mode='lns', operators=['local'], workers=2, **options)
            self.assertTrue(report['official_validated'])
            self.assertEqual(report['paths'], [[1, 5, 9], [2, 5, 9]])
            resumed = run_warm_start(directory / 'sharing.npz', directory / 'second',
                resume=directory / 'first' / 'checkpoint.json', operators=['local'], **options)
            self.assertEqual(resumed['lns_operators'], ['local'])
            self.assertEqual(resumed['paths'], report['paths'])


if __name__ == '__main__':
    unittest.main()
