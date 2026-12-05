"""Adaptive destroy/repair neighborhoods with signed-time constrained paths.

Segment reconstruction uses bounded bidirectional labels, not Dijkstra on time.
Variance-only Dijkstra remains valid as a proposal suffix for whole-route repair.
No heuristic proposal is an incumbent until full-fleet and ESA validation pass.
"""

from collections import OrderedDict, Counter
from copy import deepcopy
import heapq
import hashlib
import math
import statistics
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

    def repair_segment(self, paths, report, ship, size, rng, poll, *, exploration=0., slack=0.):
        n, p = self.network, self.network.problem
        original = paths[ship]
        if len(original)-1 < size:
            return [], dict(destroyed_edges=0, ships_repaired=0)
        start = rng.randrange(len(original)-size)
        end = start+size
        corridor = original[start:end+1]
        old_mean, old_cost = self.statistics(corridor)
        budget = old_cost*(1.+exploration)
        others = [arrival for i, arrival in enumerate(report['arrivals']) if i != ship]
        lower = max(others)-p.window if others else -math.inf
        upper = min(others)+p.window if others else math.inf
        lower, upper = lower-slack, upper+slack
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
                             old_mean, budget, forbidden, corridor, False, rng, poll)
        reverse = self._beam(corridor[-1], reverse_depth, hops, mean_lower, mean_upper,
                             old_mean, budget, forbidden, corridor, True, rng, poll)
        proposals = []
        for node, prefix, mean, cost in forward:
            poll()
            for target, suffix, tail_mean, tail_cost in reverse:
                edge = n.edge(node, target)
                if edge is None:
                    continue
                total_cost = cost+tail_cost+p.variances[edge]
                total_mean = mean+tail_mean+p.means[edge]
                if total_cost >= budget or not mean_lower <= total_mean <= mean_upper:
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
        selected = proposals[:8]
        if exploration and len(proposals) > 4:
            selected = proposals[:4]+rng.sample(proposals[4:], min(4, len(proposals)-4))
        return [fleet for _, fleet in selected], dict(destroyed_edges=size, ships_repaired=1)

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

    def propose(self, operator, paths, report, ship, rng, poll, calls, *, exploration=0., slack=0.):
        p, n = self.network.problem, self.network
        if operator.startswith('segment-'):
            return self.repair_segment(paths, report, ship, int(operator.split('-')[1]), rng, poll,
                                       exploration=exploration, slack=slack)
        if operator == 'whole-route':
            return self.repair_whole(paths, report, ship, rng, poll)
        if operator == 'multi-ship':
            return self.repair_multi(paths, report, ship, rng, poll)
        blocked = blocked_except(p, paths, {ship})
        others = [a for i, a in enumerate(report['arrivals']) if i != ship]
        lower, upper = ((max(others)-p.window, min(others)+p.window) if others else (-math.inf, math.inf))
        lower, upper = lower-slack, upper+slack
        candidates = ([_improve_route(paths[ship], n.indptr, p.targets, p.means, p.variances,
                                     p.delays[ship], lower, upper, blocked, poll=poll)] if calls % 32 == 0
                      else reconnect_segment(n, paths[ship], blocked, rng, poll))
        fleets = []
        for candidate in candidates:
            fleet = paths.copy()
            fleet[ship] = candidate
            fleets.append(fleet)
        return fleets, dict(destroyed_edges=0, ships_repaired=1)


def annealing_state(score, chromosome, overrides=None):
    config = dict(initial_temperature=score*.005, calibrate=True, schedule='geometric',
                  cooling_rate=.995, stagnation_trials=500, violations=False,
                  violation_penalty=score*4.)
    config.update(overrides or {})
    if (set(config) != {'initial_temperature', 'calibrate', 'schedule', 'cooling_rate',
                       'stagnation_trials', 'violations', 'violation_penalty'}
            or config['schedule'] not in ('geometric', 'linear', 'logarithmic')
            or type(config['calibrate']) is not bool or type(config['violations']) is not bool
            or type(config['stagnation_trials']) is not int or config['stagnation_trials'] < 1
            or not 0 < config['cooling_rate'] < 1
            or any(not math.isfinite(config[k]*20.) or config[k] <= 0 for k in ('initial_temperature', 'violation_penalty'))):
        raise ValueError('Invalid annealing configuration.')
    return dict(config=config, current_chromosome=list(chromosome),
        base_temperature=config['initial_temperature'], temperature=config['initial_temperature'],
        penalty=config['violation_penalty'], samples=[], energy_steps=0, cycle_steps=0,
        stagnation=0, reheats=0, resets=0, calibrations=0, current_moves=0,
        uphill_moves=0, infeasible_moves=0, feasible_moves=0, hashes=[], feasible_hashes=[],
        worse_objective_moves=0, max_excursion=0., max_violation=0.)


def energy(report, state, window):
    """Primary minimax objective with a small plateau gradient and time penalty."""
    f = report['fitness']
    if (f[1] or f[2] or not all(math.isfinite(v) for v in f)
            or f[3] > (.02*window if state['config']['violations'] else 0.)):
        return math.inf
    return f[0]+.01*10000*sum(report['ship_variances'])/len(report['ship_variances'])+state['penalty']*max(0., f[3])/window


def temperature(state):
    config, steps = state['config'], state['cycle_steps']
    if config['schedule'] == 'geometric':
        factor = max(.01, config['cooling_rate']**steps)
    elif config['schedule'] == 'linear':
        factor = max(.01, 1.-steps*(1.-config['cooling_rate']))
    else:
        factor = 1./(1.+math.log1p(steps)*(1.-config['cooling_rate'])*100.)
    return state['base_temperature']*factor


def metropolis(delta, heat, rng):
    # Comparing logarithms avoids exp overflow/underflow and preserves tiny T.
    return delta <= 0 or math.log(max(rng.random(), 1e-300)) < -delta/heat


def observe_delta(state, delta):
    if not math.isfinite(delta) or abs(delta) < 1e-12:
        return
    state['samples'] = (state['samples']+[abs(delta)])[-64:]
    state['energy_steps'] += 1
    if state['config']['calibrate'] and state['energy_steps'] % 16 == 0:
        # A typical observed uphill change has target probability 1/4 at the
        # start of a cycle. Recalibration changes scale, not the cooling clock.
        target = statistics.median(state['samples'])/-math.log(.25)
        initial = state['config']['initial_temperature']
        target = min(initial*20., max(initial*.02, target))
        state['base_temperature'] = math.exp(.8*math.log(state['base_temperature'])+.2*math.log(target))
        state['calibrations'] += 1


def annealing_step(search, poll):
    """Keep the walk separate: search.report/state.chromosome always mean BEST."""
    import random
    from warm_start import tuple_state
    p = search.problem
    rng = random.Random()
    rng.setstate(tuple_state(search.state['rng_state']))
    walk = dict(search.state['annealing'])
    current = getattr(search, '_annealing_report', None)
    if current is None:
        current = evaluate(p, walk['current_chromosome'], search.network)
    selections = search.state['ship_selections'].copy()
    ship = select_ship(current['ship_variances'], selections, search.state['iterations'], search.state['ship_policy'])
    stats = deepcopy(search.state['operator_stats'])
    operators = [name for name in search.state['lns_operators'] if not name.startswith('segment-')
                 or len(current['paths'][ship])-1 >= int(name.split('-')[1])]
    operator = select_operator(stats, operators or ['local'], rng)
    record = stats[operator]
    started = time.perf_counter()
    best_vector, best_report = search.state['chromosome'], search.report
    counters = dict(search.state['diagnostics'])
    candidates = []
    try:
        poll()
        workspace = getattr(search, '_repair_workspace', None)
        if workspace is None:
            workspace = RepairWorkspace(search.network, backend=search.backend)
            search._repair_workspace = workspace
        fleets, info = workspace.propose(operator, current['paths'], current, ship, rng, poll,
            record['calls'], exploration=.15, slack=.02*p.window if walk['config']['violations'] else 0.)
        counters['trials'] += 1
        counters['generated'] += len(fleets)
        record['generated'] += len(fleets)
        from incremental_evaluation import FleetEvaluator
        evaluator = getattr(search, '_annealing_evaluator', None)
        if evaluator is None:
            evaluator = FleetEvaluator(p, search.network)
            search._annealing_evaluator = evaluator
        current_energy = energy(current, walk, p.window)
        for fleet in fleets:
            poll()
            if fleet == current['paths']:
                counters['unchanged'] += 1
                continue
            report = (evaluate(p, p.encode(fleet), search.network) if search.backend == 'reference'
                      else evaluator.evaluate(fleet, current))
            counters['evaluated'] += 1
            record['evaluated'] += 1
            if report['fitness'][1] or report['fitness'][2]:
                counters['path_rejected'] += 1
                record['invalid_rejected'] += 1
            elif report['fitness'][3] > 0:
                counters['arrival_rejected'] += 1
                record['arrival_rejected'] += 1
            elif report['feasible']:
                record['feasible'] += 1
                if report['fitness'][0] < search.report['fitness'][0]:
                    counters['feasible_primary_candidates'] += 1
            value = energy(report, walk, p.window)
            if math.isfinite(value):
                candidates.append((value, report))
                observe_delta(walk, value-current_energy)
            if report['feasible'] and search.rank(report) < search.rank(best_report):
                best_vector, best_report = p.encode(fleet), report
        if best_vector is not search.state['chromosome']:
            best_report = search.checked_report(best_vector)
        moved = False
        walk['temperature'] = temperature(walk)
        if candidates:
            if search.state['acceptance'] == 'greedy-expanded':
                value, candidate = min(candidates, key=lambda item: search.rank(item[1]))
                moved = candidate['feasible'] and search.rank(candidate) < search.rank(current)
            else:
                value, candidate = rng.choice(candidates)
                moved = metropolis(value-current_energy, walk['temperature'], rng)
            walk['cycle_steps'] += 1
            if moved:
                vector = p.encode(candidate['paths'])
                walk['current_chromosome'] = vector
                walk['current_moves'] += 1
                walk['uphill_moves'] += int(value > current_energy+1e-12)
                walk['worse_objective_moves'] += int(candidate['fitness'][0] > current['fitness'][0])
                walk['infeasible_moves'] += int(not candidate['feasible'])
                walk['feasible_moves'] += int(candidate['feasible'])
                walk['max_excursion'] = max(walk['max_excursion'], candidate['fitness'][0]-best_report['fitness'][0])
                walk['max_violation'] = max(walk['max_violation'], max(0., candidate['fitness'][3]))
                key = hashlib.sha256(str(vector).encode('ascii')).hexdigest()
                for name in (('hashes', 'feasible_hashes') if candidate['feasible'] else ('hashes',)):
                    if key not in walk[name] and len(walk[name]) < 4096:
                        walk[name] = walk[name]+[key]
                current = candidate
        improved = best_vector is not search.state['chromosome']
        walk['stagnation'] = 0 if improved else walk['stagnation']+1
        if walk['stagnation'] >= walk['config']['stagnation_trials']:
            walk['reheats'] += 1
            walk['stagnation'], walk['cycle_steps'] = 0, 0
            walk['base_temperature'] = min(walk['config']['initial_temperature']*20., walk['base_temperature']*1.5)
            if walk['reheats'] % 3 == 0:
                walk['current_chromosome'], current = best_vector.copy(), best_report
                walk['resets'] += 1
        walk['temperature'] = temperature(walk)
    except (TimeoutError, KeyboardInterrupt):
        aborted = deepcopy(search.state['operator_stats'])
        aborted[operator]['timeouts'] += 1
        aborted[operator]['seconds'] += time.perf_counter()-started
        search.state = dict(search.state, operator_stats=aborted)
        raise
    # Legacy diagnostics and operator rewards refer to BEST updates; exploratory
    # walk acceptances have their own counters and never masquerade as exports.
    primary = improved and best_report['fitness'][0] < search.report['fitness'][0]
    gain = max(0., search.report['fitness'][0]-best_report['fitness'][0])
    counters['accepted'] += int(improved)
    counters['accepted_primary'] += int(primary)
    counters['accepted_plateau'] += int(improved and not primary)
    counters['rejected'] = counters['generated']-counters['accepted']
    counters['rejected_other'] = counters['rejected']-counters['arrival_rejected']-counters['path_rejected']-counters['unchanged']
    record['calls'] += 1
    record['failed_repairs'] += int(not fleets)
    record['accepted'] += int(improved)
    record['primary'] += int(primary)
    record['secondary'] += int(improved and not primary)
    record['objective_gain'] += gain
    record['reward'] += (9. if primary else 2. if improved else 0.)+100*gain/max(search.report['fitness'][0], 1e-12)
    record['destroyed_edges'] += info['destroyed_edges']
    record['ships_repaired'] += info['ships_repaired']
    record['seconds'] += time.perf_counter()-started
    if improved:
        for before, after in zip(search.report['paths'], best_report['paths']):
            record['changed_edges'] += sum((Counter(zip(before, before[1:]))-Counter(zip(after, after[1:]))).values())
    selections[ship] += 1
    acceptances = search.state['ship_acceptances'].copy()
    acceptances[ship] += int(improved)
    counts = search.state['objective_ship_counts'].copy()
    for i, v in enumerate(current['ship_variances']):
        counts[i] += int(v == max(current['ship_variances']))
    search.state, search.report = dict(search.state, chromosome=best_vector, annealing=walk,
        iterations=search.state['iterations']+1, rng_state=rng.getstate(), operator_stats=stats,
        diagnostics=counters, ship_selections=selections, ship_acceptances=acceptances,
        objective_ship_counts=counts), best_report
    search._annealing_report = current


def step(search, poll):
    """One atomic adaptive LNS trial; all acceptance uses the full fleet."""
    if search.state.get('acceptance', 'greedy') != 'greedy':
        return annealing_step(search, poll)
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
            report = search.candidate_report(fleet)
            counters['evaluated'] += 1
            record['evaluated'] += 1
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
