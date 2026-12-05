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


def arrival_state(problem, report, centre=None):
    fixed = centre
    centre = (min(report['arrivals'])+max(report['arrivals']))/2 if centre is None else centre
    return dict(anchor=centre, fixed=fixed,
                trials=0, level=0, windows=[], routes=[[] for _ in range(problem.n_ships)])


def select_window(state, problem, report, rng):
    """Coarse coverage, dyadic local refinement, then success-biased revisits.

    Failed finite beam searches are evidence for cooldown, never certificates
    that a time interval is infeasible. All centres refer to full-width windows.
    """
    width = problem.window
    anchor = state['anchor']
    records = state['windows']
    def add(centre):
        if not any(abs(r['centre']-centre) < width/4096 for r in records):
            records.append(dict(centre=centre, visits=0, feasible=0, best_score=None,
                accepted=0, failures=0, cooldown=0, skipped=0, reused=0, repaired=0, timeouts=0, seconds=0.))
    if state['fixed'] is not None:
        add(state['fixed'])
        return records[0]
    if not records:
        for offset in (0., -.25, .25, -.5, .5):
            add(anchor+offset*width)
    if state['trials'] and state['trials'] % 4 == 0:
        promising = sorted(records, key=lambda r: (r['best_score'] is None,
            r['best_score'] if r['best_score'] is not None else math.inf, abs(r['centre']-anchor)))
        centre = promising[0]['centre']
        step = width/max(4., 4.*2**min(state['level'], 7))
        state['level'] += 1
        for offset in (-step, step):
            add(centre+offset)
        # Also try the current fleet's centre as routes evolve.
        add((min(report['arrivals'])+max(report['arrivals']))/2)
        if len(records) > 33:
            records.sort(key=lambda r: (r['best_score'] is None, r['best_score'] or math.inf, -r['visits']))
            del records[33:]
    unseen = [r for r in records if not r['visits']]
    if unseen:
        return unseen[0]
    eligible = [r for r in records if r['cooldown'] <= state['trials']] or records
    if state['trials'] % 5 == 0:
        return min(eligible, key=lambda r: r['visits'])
    score = report['fitness'][0]
    def priority(r):
        observed = r['best_score'] if r['best_score'] is not None else score*1.05
        return (observed + score*.02*r['failures']/max(1, r['visits'])
                - score*.02*math.sqrt(math.log(state['trials']+1)/max(1, r['visits'])))
    return min(eligible, key=lambda r: (priority(r), rng.random()))


def validate_arrival_state(state, problem, network):
    """Validate archived route data before a resumed search uses its costs."""
    try:
        if (not math.isfinite(state['anchor']) or len(state['routes']) != problem.n_ships
                or len(state['windows']) > 33
                or any(type(state[k]) is not int or state[k] < 0 for k in ('trials', 'level'))
                or state['fixed'] is not None and not math.isfinite(state['fixed'])):
            raise ValueError
        for record in state['windows']:
            if (not math.isfinite(record['centre'])
                    or any(type(record[k]) is not int or record[k] < 0 for k in
                           ('visits', 'feasible', 'accepted', 'failures', 'cooldown', 'skipped', 'reused', 'repaired', 'timeouts'))
                    or not math.isfinite(record['seconds']) or record['seconds'] < 0
                    or record['best_score'] is not None and (not math.isfinite(record['best_score']) or record['best_score'] < 0)):
                raise ValueError
        for ship, bank in enumerate(state['routes']):
            if len(bank) > 12:
                raise ValueError
            for route in bank:
                path = route['path']
                if (not path or path[0] not in problem.origins[ship] or path[-1] != problem.destination
                        or len(path)-1 > problem.jump_limit
                        or any(type(node) is not int or not 1 <= node <= problem.n_nodes for node in path)
                        or any(network.edge(a, b) is None for a, b in zip(path, path[1:]))
                        or route['arrival'] != route_arrival(network, ship, path)
                        or route['cost'] != route_statistics(network, path)[1]
                        or route['bucket'] != round((route['arrival']-state['anchor'])/(problem.window/128))):
                    raise ValueError
    except (KeyError, TypeError, OverflowError, ValueError, IndexError) as exc:
        raise ValueError('Invalid arrival search checkpoint.') from exc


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

    def repair_segment(self, paths, report, ship, size, rng, poll, *, bounds=None, cost_ceiling=None):
        n, p = self.network, self.network.problem
        original = paths[ship]
        if len(original)-1 < size:
            return [], dict(destroyed_edges=0, ships_repaired=0)
        start = rng.randrange(len(original)-size)
        end = start+size
        corridor = original[start:end+1]
        old_mean, old_cost = self.statistics(corridor)
        budget = old_cost if cost_ceiling is None else old_cost+cost_ceiling-self.statistics(original)[1]
        others = [arrival for i, arrival in enumerate(report['arrivals']) if i != ship]
        lower = max(others)-p.window if others else -math.inf
        upper = min(others)+p.window if others else math.inf
        if bounds is not None:
            lower, upper = bounds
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
        return [fleet for _, fleet in proposals[:8]], dict(destroyed_edges=size, ships_repaired=1)

    def remember_routes(self, state, paths):
        """Bounded archive of real routes, including alternatives from rejected fleets."""
        width = self.network.problem.window
        for ship, path in enumerate(paths):
            arrival, cost = self.arrival(ship, path), self.statistics(path)[1]
            bucket = round((arrival-state['anchor'])/(width/128))
            bank = state['routes'][ship]
            entry = dict(arrival=arrival, cost=cost, bucket=bucket, path=path.copy())
            previous = next((r for r in bank if r['bucket'] == bucket), None)
            if previous is None or cost < previous['cost']:
                if previous is not None:
                    bank.remove(previous)
                bank.append(entry)
                if len(bank) > 12:
                    bank.pop(0)

    def repair_window(self, paths, report, ship, rng, poll, state):
        """Reuse most routes and jointly reconnect boundary/bottleneck ships.

        Intermediate routes may cost more than their old routes, but stay below
        the fleet's current maximum variance. Only the complete fleet can commit.
        """
        p, n = self.network.problem, self.network
        state = deepcopy(state)
        self.remember_routes(state, paths)
        record = select_window(state, p, report, rng)
        started = time.perf_counter()
        # No suffix-tree rebuilds: a failed interval gets at most 0.15s of repair.
        deadline = started+.15
        def bounded_poll():
            poll()
            if time.perf_counter() >= deadline:
                raise WindowTimeout
        margin = min(p.window*1e-6, 1e-6)
        lower, upper = record['centre']-p.window/2+margin, record['centre']+p.window/2-margin
        outside = [i for i, a in enumerate(report['arrivals']) if not lower <= a <= upper]
        removed = set(outside+[ship])
        info = dict(destroyed_edges=0, ships_repaired=0, arrival_state=state,
                    arrival_record=record, window_timeout=False)
        fleets = []
        try:
            # Repair is deliberately bounded; this is work screening, not a
            # mathematical infeasibility or objective lower-bound certificate.
            gap = max((max(lower-report['arrivals'][i], report['arrivals'][i]-upper, 0.) for i in outside), default=0.)
            if len(removed) > 4 or gap > 40*max(abs(self.mean_min), abs(self.mean_max)):
                record['skipped'] += 1
                return [], info
            fleet = paths.copy()
            ceiling = max(report['ship_variances'])
            blocked = blocked_except(p, paths, removed)
            # Boundary repairs first; a slightly more expensive boundary route
            # can unlock a lower minimax cost for another ship.
            order = sorted(removed, key=lambda i: (i not in outside, -report['ship_variances'][i]))
            for selected in order:
                bounded_poll()
                original = fleet[selected]
                options = [r['path'] for r in state['routes'][selected]
                    if lower <= r['arrival'] <= upper and r['cost'] <= ceiling
                    and not any(blocked[node] for node in r['path'][:-1])]
                reused_paths = {tuple(path) for path in options}
                candidate = min(options, key=lambda path: self.statistics(path)[1]) if options else None
                polished = _improve_route(original, n.indptr, p.targets, p.means, p.variances,
                    p.delays[selected], lower, upper, blocked, poll=bounded_poll)
                if lower <= self.arrival(selected, polished) <= upper and self.statistics(polished)[1] <= ceiling:
                    if candidate is None or self.statistics(polished)[1] < self.statistics(candidate)[1]:
                        candidate = polished
                # Focus beam work on a few random incumbent segments. Time and
                # non-improvement cooldown prevent repeated expensive failures.
                for size in (min(3, len(original)-1), 5, 10, 20):
                    if size < 2:
                        continue
                    if len(original)-1 < size:
                        continue
                    info['destroyed_edges'] += size
                    proposals, _ = self.repair_segment(fleet, report, selected, size, rng, bounded_poll,
                        bounds=(lower, upper), cost_ceiling=ceiling)
                    for proposal in proposals:
                        self.remember_routes(state, proposal)
                        route = proposal[selected]
                        if candidate is None or self.statistics(route)[1] < self.statistics(candidate)[1]:
                            candidate = route
                    if candidate is not None and candidate != original:
                        break
                if candidate is None:
                    return [], info
                record['reused'] += int(tuple(candidate) in reused_paths)
                record['repaired'] += int(candidate != original)
                fleet[selected] = candidate
                info['ships_repaired'] += 1
                self.remember_routes(state, fleet)
                for node in candidate[:-1]:
                    blocked[node] = True
            if all(lower <= self.arrival(i, route) <= upper for i, route in enumerate(fleet)):
                fleets = [fleet]
            return fleets, info
        except WindowTimeout:
            info['window_timeout'] = True
            record['timeouts'] += 1
            return [], info
        finally:
            record['seconds'] += time.perf_counter()-started
            record['visits'] += 1
            state['trials'] += 1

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


class WindowTimeout(Exception):
    """The per-window work allowance expired, not the invocation deadline."""


def step(search, poll, arrival_only=False):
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
    operators = [name for name in search.state.get('lns_operators', DEFAULT_OPERATORS)
                 if not name.startswith('segment-') or len(search.report['paths'][ship])-1 >= int(name.split('-')[1])]
    if not operators:
        operators = ['local']
    operator = 'arrival-window' if arrival_only else select_operator(stats, operators, rng)
    started = time.perf_counter()
    record = stats[operator]
    try:
        poll()
        workspace = getattr(search, '_repair_workspace', None)
        if workspace is None:
            workspace = RepairWorkspace(search.network, backend=search.backend)
            search._repair_workspace = workspace
        if arrival_only:
            fleets, info = workspace.repair_window(search.report['paths'], search.report, ship,
                rng, poll, search.state['arrival_search'])
        else:
            fleets, info = workspace.propose(operator, search.report['paths'], search.report, ship,
                                             rng, poll, record['calls'])
        counters = dict(search.state['diagnostics'])
        counters['trials'] += 1
        counters['generated'] += len(fleets)
        record['generated'] += len(fleets)
        best_vector, best_report = search.state['chromosome'], search.report
        window_scores = []
        archived = None
        for fleet in fleets:
            poll()
            if fleet == search.report['paths']:
                counters['unchanged'] += 1
                if arrival_only:
                    window_scores.append(search.report['fitness'][0])
                continue
            if not arrival_only and search.state.get('arrival_strategy') == 'adaptive':
                if archived is None:
                    archived = deepcopy(search.state['arrival_search'])
                workspace.remember_routes(archived, fleet)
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
                window_scores.append(report['fitness'][0])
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
    if arrival_only:
        window = info['arrival_record']
        window['feasible'] += len(window_scores)
        if window_scores:
            score = min(window_scores)
            window['best_score'] = score if window['best_score'] is None else min(score, window['best_score'])
        window['accepted'] += int(accepted)
        window['failures'] += int(not accepted)
        window['cooldown'] = info['arrival_state']['trials'] + (0 if accepted else min(64, 2**min(6, window['failures'])))
        search.state['arrival_search'] = info['arrival_state']
    elif archived is not None:
        search.state['arrival_search'] = archived
