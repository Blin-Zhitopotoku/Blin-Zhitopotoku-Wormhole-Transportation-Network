"""Adaptive destroy/repair neighborhoods with signed-time constrained paths.

Segment reconstruction uses bounded bidirectional labels, not Dijkstra on time.
Variance-only Dijkstra remains valid as a proposal suffix for whole-route repair.
No heuristic proposal is an incumbent until full-fleet and ESA validation pass.
"""

from collections import OrderedDict, Counter
from copy import deepcopy
import heapq
import math
import time

from bottlenecks import select_ship
from routing import _construct, _improve_route, reconnect_segment
from wormhole_solver import evaluate, f32


OPERATORS = ('local', 'segment-3', 'segment-5', 'segment-10', 'segment-20',
             'whole-route', 'multi-ship')
# Retained after the all-operator pilot; the other required operators remain
# available explicitly and are covered by reconstruction/feasibility tests.
DEFAULT_OPERATORS = ('local', 'segment-5', 'segment-10', 'segment-20')
NOMINAL_COST = dict(zip(OPERATORS, (1., 1., 1.5, 3., 6., 35., 70.)))


def empty_operator_stats():
    return dict(calls=0, generated=0, evaluated=0, feasible=0, accepted=0,
                primary=0, secondary=0, arrival_rejected=0, invalid_rejected=0,
                failed_repairs=0, timeouts=0, seconds=0., objective_gain=0.,
                reward=0., destroyed_edges=0, changed_edges=0, ships_repaired=0)


def operator_weights(stats, operators):
    """Deterministic success/work priors; measured seconds are telemetry only."""
    return {name: (.2 + stats[name]['reward']/max(1, stats[name]['calls']))
            / NOMINAL_COST[name] for name in operators}


def select_operator(stats, operators, rng):
    for name in operators:
        if stats[name]['calls'] == 0:
            return name
    weights = operator_weights(stats, operators)
    return rng.choices(list(operators), weights=[weights[name] for name in operators], k=1)[0]


def route_statistics(network, path):
    edges = [network.edge(a, b) for a, b in zip(path, path[1:])]
    return (sum(network.problem.means[e] for e in edges),
            sum(network.problem.variances[e] for e in edges))


def route_arrival(network, ship, path):
    mean = 0.
    for a, b in zip(path, path[1:]):
        edge = network.edge(a, b)
        if edge is None:
            return math.inf
        mean = f32(mean+network.problem.means[edge])
    return f32(mean+network.problem.delays[ship])


def blocked_except(problem, paths, removed):
    blocked = [False]*(problem.n_nodes+1)
    for ship, path in enumerate(paths):
        if ship not in removed:
            for node in path[:-1]:
                blocked[node] = True
    return blocked


class RepairWorkspace:
    """Transient, correctness-keyed suffix cache; never stores incumbent state."""

    def __init__(self, network, beam_width=48, backend="optimized"):
        self.network = network
        self.backend = backend
        self.numpy_arrays = None
        if backend == "optimized":
            try:
                import numpy as np
                self.numpy_arrays = {name: np.frombuffer(getattr(network.problem, name), dtype="f4" if name in ("means", "variances") else "i4")
                                     for name in ("sources", "targets", "means", "variances")}
                self.numpy_arrays.update({name: np.frombuffer(getattr(network, name), dtype="i4")
                                          for name in ("indptr", "reverse_ptr", "reverse_edges")})
            except ImportError:
                pass
        self.beam_width = beam_width
        bounds = getattr(network, "mean_bounds", None)
        self.mean_min, self.mean_max = bounds if bounds is not None else (min(network.problem.means), max(network.problem.means))
        self.suffix_cache = OrderedDict()
        self.statistics_cache = OrderedDict()
        self.arrival_cache = OrderedDict()

    def statistics(self, path):
        if self.backend == "reference":
            return route_statistics(self.network, path)
        key = tuple(path)
        if key not in self.statistics_cache:
            self.statistics_cache[key] = route_statistics(self.network, path)
            if len(self.statistics_cache) > 256:
                self.statistics_cache.popitem(last=False)
        self.statistics_cache.move_to_end(key)
        return self.statistics_cache[key]

    def arrival(self, ship, path):
        if self.backend == "reference":
            return route_arrival(self.network, ship, path)
        key = (ship, tuple(path))
        if key not in self.arrival_cache:
            self.arrival_cache[key] = route_arrival(self.network, ship, path)
            if len(self.arrival_cache) > 64:
                self.arrival_cache.popitem(last=False)
        self.arrival_cache.move_to_end(key)
        return self.arrival_cache[key]

    def suffixes(self, blocked, poll):
        key = frozenset(i for i, value in enumerate(blocked) if value)
        if key not in self.suffix_cache:
            result = self.network.suffixes(blocked, poll=poll)
            self.suffix_cache[key] = result
            if len(self.suffix_cache) > 4:
                self.suffix_cache.popitem(last=False)
        self.suffix_cache.move_to_end(key)
        return self.suffix_cache[key]

    def _beam(self, anchor, depth_limit, total_hops, lower, upper, desired, budget,
              forbidden, corridor, reverse, rng, poll):
        n, p = self.network, self.network.problem
        # Label = (node, path in forward graph order, mean, variance).
        beam = [(anchor, [anchor], 0., 0.)]
        scale = budget/max(abs(desired), .001)
        if self.numpy_arrays is not None:
            import numpy as np
            forbidden_mask = np.zeros(n.n_nodes+1, dtype=np.bool_)
            if forbidden:
                forbidden_mask[list(forbidden)] = True
        for depth in range(1, depth_limit+1):
            if self.numpy_arrays is not None:
                from vector_beam import expand
                beam = expand(self, beam, depth, total_hops, lower, upper, scale, budget,
                              forbidden_mask, reverse, rng, poll)
            else:
                beam = self._python_expand(beam, depth, total_hops, lower, upper, scale,
                                           budget, forbidden, reverse, rng, poll)
            # Preserve the incumbent corridor as one additional label.
            if depth < len(corridor):
                path = corridor[-depth-1:] if reverse else corridor[:depth+1]
                if not any(node in forbidden for node in (path[:-1] if reverse else path[1:])):
                    mean, cost = self.statistics(path)
                    beam.append((path[0] if reverse else path[-1], path, mean, cost))
            if not beam:
                break
        return beam if depth_limit == 0 or (beam and len(beam[0][1]) == depth_limit+1) else []

    def _python_expand(self, beam, depth, total_hops, lower, upper, scale, budget,
                       forbidden, reverse, rng, poll):
        n, p = self.network, self.network.problem
        pool = []
        for node, path, mean, cost in beam:
            poll()
            indices = (range(n.reverse_ptr[node], n.reverse_ptr[node+1]) if reverse
                       else range(n.indptr[node], n.indptr[node+1]))
            for offset, index in enumerate(indices):
                if offset % 256 == 0:
                    poll()
                edge = n.reverse_edges[index] if reverse else index
                nxt = p.sources[edge] if reverse else p.targets[edge]
                if nxt in forbidden or nxt in path:
                    continue
                new_cost = cost+p.variances[edge]
                if new_cost >= budget:
                    continue
                new_mean = mean+p.means[edge]
                remaining = total_hops-depth
                # Optimistic bounds allow BOTH signs. No earlier-time
                # dominance rule, negative-time Dijkstra, or monotone walk.
                if (new_mean+remaining*self.mean_min > upper
                        or new_mean+remaining*self.mean_max < lower):
                    continue
                proportion = depth/total_hops
                deviation = max(lower*proportion-new_mean,
                                new_mean-upper*proportion, 0.)
                rank = (new_cost+scale*deviation)*rng.uniform(1., 1.1)
                sequence = ([nxt]+path if reverse else path+[nxt]) if self.backend == "reference" else path
                pool.append((rank, nxt, sequence, new_mean, new_cost))
        best = heapq.nsmallest(self.beam_width, pool, key=lambda label: label[0])
        if self.backend == "reference":
            return [(node, path, mean, cost) for _, node, path, mean, cost in best]
        return [(node, [node]+path if reverse else path+[node], mean, cost)
                for _, node, path, mean, cost in best]

    def repair_segment(self, paths, report, ship, size, rng, poll):
        n, p = self.network, self.network.problem
        original = paths[ship]
        if len(original)-1 < size:
            return [], dict(destroyed_edges=0, ships_repaired=0)
        start = rng.randrange(len(original)-size)
        end = start+size
        corridor = original[start:end+1]
        old_mean, old_cost = self.statistics(corridor)
        others = [arrival for i, arrival in enumerate(report['arrivals']) if i != ship]
        lower = max(others)-p.window if others else -math.inf
        upper = min(others)+p.window if others else math.inf
        # This tolerance affects proposals only. Exact float32 arrival checks
        # below and complete ESA validation remain mandatory.
        tolerance = max(1e-6, abs(report['arrivals'][ship])*2e-6)
        mean_lower = old_mean+lower-report['arrivals'][ship]-tolerance
        mean_upper = old_mean+upper-report['arrivals'][ship]+tolerance
        if not others:
            mean_lower, mean_upper = old_mean-1., old_mean+1.
        forbidden = {node for i, path in enumerate(paths) if i != ship for node in path[:-1]}
        forbidden.update(original[:start]+original[end+1:])
        forbidden.update((corridor[0], corridor[-1]))
        max_hops = p.jump_limit-(len(original)-1-size)
        hops = min(max_hops, max(2, size+rng.choice((-1, 0, 1, 2))))
        forward_depth = (hops-1)//2
        reverse_depth = hops-1-forward_depth
        forward = self._beam(corridor[0], forward_depth, hops, mean_lower, mean_upper,
                             old_mean, old_cost, forbidden, corridor, False, rng, poll)
        reverse = self._beam(corridor[-1], reverse_depth, hops, mean_lower, mean_upper,
                             old_mean, old_cost, forbidden, corridor, True, rng, poll)
        proposals = []
        for node, prefix, mean, cost in forward:
            poll()
            for target, suffix, tail_mean, tail_cost in reverse:
                edge = n.edge(node, target)
                if edge is None:
                    continue
                total_cost = cost+tail_cost+p.variances[edge]
                total_mean = mean+tail_mean+p.means[edge]
                if total_cost >= old_cost or not mean_lower <= total_mean <= mean_upper:
                    continue
                if set(prefix).intersection(suffix):
                    continue
                candidate = original[:start]+prefix+suffix+original[end+1:]
                if len(candidate)-1 > p.jump_limit or not lower <= self.arrival(ship, candidate) <= upper:
                    continue
                fleet = paths.copy()
                fleet[ship] = candidate
                proposals.append((total_cost, fleet))
        proposals.sort(key=lambda item: item[0])
        return [fleet for _, fleet in proposals[:8]], dict(destroyed_edges=size, ships_repaired=1)

    def _whole(self, ship, blocked, lower, upper, rng, poll):
        n, p = self.network, self.network.problem
        successor, suffix_mean, suffix_hops = self.suffixes(blocked, poll)
        origins = p.origins[ship].copy()
        rng.shuffle(origins)
        path, _ = _construct(n.indptr, p.targets, p.means, p.variances, origins,
                             p.delays[ship], p.destination, p.jump_limit, lower, upper,
                             blocked, successor, suffix_mean, suffix_hops,
                             max(28, 2*len(origins)), rng.randrange(2**31), poll=poll)
        if not path:
            return None
        path = _improve_route(path, n.indptr, p.targets, p.means, p.variances,
                              p.delays[ship], lower, upper, blocked, poll=poll)
        return path if lower <= route_arrival(n, ship, path) <= upper else None

    def repair_whole(self, paths, report, ship, rng, poll):
        p = self.network.problem
        blocked = blocked_except(p, paths, {ship})
        others = [a for i, a in enumerate(report['arrivals']) if i != ship]
        lower = max(others)-p.window if others else report['arrivals'][ship]-p.window/2
        upper = min(others)+p.window if others else report['arrivals'][ship]+p.window/2
        path = self._whole(ship, blocked, lower, upper, rng, poll)
        fleet = paths.copy()
        fleet[ship] = path
        return ([fleet] if path else []), dict(destroyed_edges=len(paths[ship])-1, ships_repaired=1)

    def repair_multi(self, paths, report, ship, rng, poll):
        p = self.network.problem
        remaining = [i for i in range(p.n_ships) if i != ship]
        if not remaining:
            return [], dict(destroyed_edges=0, ships_repaired=0)
        if rng.random() < .5:
            partner = max(remaining, key=lambda i: report['ship_variances'][i])
        elif report['arrivals'][ship]-p.delays[ship] >= 0:
            partner = max(remaining, key=lambda i: report['arrivals'][i])
        else:
            partner = min(remaining, key=lambda i: report['arrivals'][i])
        removed = {ship, partner}
        outside = [a for i, a in enumerate(report['arrivals']) if i not in removed]
        start_lower = max(outside)-p.window if outside else min(report['arrivals'])-p.window/2
        start_upper = min(outside) if outside else max(report['arrivals'])
        if start_lower > start_upper:
            return [], dict(destroyed_edges=0, ships_repaired=0)
        margin = min(p.window*1e-5, (start_upper-start_lower)/4)
        interval_start = rng.uniform(start_lower+margin, start_upper-margin)
        lower, upper = interval_start+margin, interval_start+p.window-margin
        if any(not lower <= a <= upper for a in outside):
            return [], dict(destroyed_edges=0, ships_repaired=0)
        blocked = blocked_except(p, paths, removed)
        order = [ship, partner]
        rng.shuffle(order)
        fleet = paths.copy()
        info = dict(destroyed_edges=sum(len(paths[i])-1 for i in removed), ships_repaired=2)
        for selected in order:
            poll()
            path = self._whole(selected, blocked, lower, upper, rng, poll)
            if not path:
                return [], info
            fleet[selected] = path
            for node in path[:-1]:
                blocked[node] = True
        return [fleet], info

    def propose(self, operator, paths, report, ship, rng, poll, calls):
        p, n = self.network.problem, self.network
        if operator.startswith('segment-'):
            return self.repair_segment(paths, report, ship, int(operator.split('-')[1]), rng, poll)
        if operator == 'whole-route':
            return self.repair_whole(paths, report, ship, rng, poll)
        if operator == 'multi-ship':
            return self.repair_multi(paths, report, ship, rng, poll)
        blocked = blocked_except(p, paths, {ship})
        others = [a for i, a in enumerate(report['arrivals']) if i != ship]
        lower, upper = ((max(others)-p.window, min(others)+p.window) if others else (-math.inf, math.inf))
        candidates = ([_improve_route(paths[ship], n.indptr, p.targets, p.means, p.variances,
                                     p.delays[ship], lower, upper, blocked, poll=poll)] if calls % 32 == 0
                      else reconnect_segment(n, paths[ship], blocked, rng, poll))
        fleets = []
        for candidate in candidates:
            fleet = paths.copy()
            fleet[ship] = candidate
            fleets.append(fleet)
        return fleets, dict(destroyed_edges=0, ships_repaired=1)


def step(search, poll):
    """One atomic adaptive LNS trial; all acceptance uses the full fleet."""
    import random
    from warm_start import tuple_state
    p = search.problem
    rng = random.Random()
    rng.setstate(tuple_state(search.state['rng_state']))
    selections = search.state['ship_selections'].copy()
    policy = search.state['ship_policy']
    ship = select_ship(search.report['ship_variances'], selections, search.state['iterations'], policy)
    stats = deepcopy(search.state['operator_stats'])
    operators = [name for name in search.state['lns_operators']
                 if not name.startswith('segment-') or len(search.report['paths'][ship])-1 >= int(name.split('-')[1])]
    if not operators:
        operators = ['local']
    operator = select_operator(stats, operators, rng)
    started = time.perf_counter()
    record = stats[operator]
    try:
        poll()
        workspace = getattr(search, '_repair_workspace', None)
        if workspace is None:
            workspace = RepairWorkspace(search.network, backend=search.backend)
            search._repair_workspace = workspace
        fleets, info = workspace.propose(operator, search.report['paths'], search.report, ship,
                                         rng, poll, record['calls'])
        counters = dict(search.state['diagnostics'])
        counters['trials'] += 1
        counters['generated'] += len(fleets)
        record['generated'] += len(fleets)
        best_vector, best_report = search.state['chromosome'], search.report
        for fleet in fleets:
            poll()
            if fleet == search.report['paths']:
                counters['unchanged'] += 1
                continue
            counters['evaluated'] += 1
            record['evaluated'] += 1
            try:
                report = search.candidate_report(fleet)
            except ValueError:
                # Bounds, encoding and jump-limit failures must not abort a
                # trial or allow a truncated route to become the incumbent.
                counters['path_rejected'] += 1
                record['invalid_rejected'] += 1
                continue
            individual = any(a < b for a, b in zip(report['ship_variances'], search.report['ship_variances']))
            if report['fitness'][1] or report['fitness'][2]:
                counters['path_rejected'] += 1
                record['invalid_rejected'] += 1
            elif report['fitness'][3] > 0:
                counters['arrival_rejected'] += 1
                counters['individual_improvements_arrival_rejected'] += int(individual)
                record['arrival_rejected'] += 1
            elif report['feasible']:
                record['feasible'] += 1
                counters['individual_improvements_without_global_gain'] += int(individual and report['fitness'][0] >= search.report['fitness'][0])
                counters['feasible_primary_candidates'] += int(report['fitness'][0] < search.report['fitness'][0])
            if report['feasible'] and search.rank(report) < search.rank(best_report):
                best_vector, best_report = p.encode(fleet), report
        if best_vector is not search.state['chromosome']:
            best_report = search.checked_report(best_vector)
            if best_report['fitness'][0] > search.loaded_score or search.rank(best_report) >= search.rank(search.report):
                best_vector, best_report = search.state['chromosome'], search.report
    except (TimeoutError, KeyboardInterrupt):
        # Only telemetry changes on a partial trial. RNG, calls, reward and all
        # scheduler decisions roll back, so resumption retries the same trial.
        aborted = deepcopy(search.state['operator_stats'])
        aborted[operator]['timeouts'] += 1
        aborted[operator]['seconds'] += time.perf_counter()-started
        search.state = dict(search.state, operator_stats=aborted)
        raise
    accepted = best_vector is not search.state['chromosome']
    primary = accepted and best_report['fitness'][0] < search.report['fitness'][0]
    gain = max(0., search.report['fitness'][0]-best_report['fitness'][0])
    counters['accepted'] += int(accepted)
    counters['accepted_primary'] += int(primary)
    counters['accepted_plateau'] += int(accepted and not primary)
    counters['rejected'] = counters['generated']-counters['accepted']
    counters['rejected_other'] = counters['rejected']-counters['arrival_rejected']-counters['path_rejected']-counters['unchanged']
    record['calls'] += 1
    record['failed_repairs'] += int(not fleets)
    record['accepted'] += int(accepted)
    record['primary'] += int(primary)
    record['secondary'] += int(accepted and not primary)
    record['objective_gain'] += gain
    record['reward'] += (9. if primary else 2. if accepted else 0.) + (100*gain/max(search.report['fitness'][0], 1e-12))
    record['destroyed_edges'] += info['destroyed_edges']
    record['ships_repaired'] += info['ships_repaired']
    record['seconds'] += time.perf_counter()-started
    if accepted:
        for before, after in zip(search.report['paths'], best_report['paths']):
            record['changed_edges'] += sum((Counter(zip(before, before[1:]))-Counter(zip(after, after[1:]))).values())
    selections[ship] += 1
    acceptances = search.state['ship_acceptances'].copy()
    acceptances[ship] += int(accepted)
    objective_counts = search.state['objective_ship_counts'].copy()
    maximum = max(search.report['ship_variances'])
    for i, variance in enumerate(search.report['ship_variances']):
        objective_counts[i] += int(variance == maximum)
    search.state, search.report = dict(search.state, chromosome=best_vector,
        iterations=search.state['iterations']+1, rng_state=rng.getstate(),
        ship_selections=selections, ship_acceptances=acceptances, objective_ship_counts=objective_counts,
        diagnostics=counters, operator_stats=stats), best_report
