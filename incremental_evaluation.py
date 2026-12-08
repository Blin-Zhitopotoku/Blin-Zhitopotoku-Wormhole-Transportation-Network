"""Exact fleet evaluation reusing immutable ship traces and untouched node costs.

Times and penalized edge costs retain the ESA float32 rounding points; sums
remain in route order. A changed visit can alter costs on unchanged ships.
"""

from collections import OrderedDict

from wormhole_solver import evaluate, f32, sequential_sum


class FleetEvaluator:
    def __init__(self, problem, network, cache_size=64):
        self.p, self.n = problem, network
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.base_report = None
        self.trace_hits = self.trace_misses = 0

    def trace(self, ship, path):
        key = (ship, tuple(path))
        if key in self.cache:
            self.trace_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.trace_misses += 1
        p = self.p
        clock, mean, edges, visits = p.delays[ship], 0., [], {}
        valid = True
        for jump, (source, target) in enumerate(zip(path, path[1:])):
            edge = self.n.edge(source, target)
            if edge is None:
                valid = False
                break
            visits.setdefault(source, []).append((clock, ship, jump, edge))
            clock = f32(clock+p.means[edge])
            mean = f32(mean+p.means[edge])
            edges.append(edge)
        visits.setdefault(path[-1], []).append((clock, ship, len(path)-1, None))
        result = (visits, edges, f32((mean if valid else ship*p.window)+p.delays[ship]),
                  int(path[0] not in p.origins[ship]), int(not valid))
        self.cache[key] = result
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

    def _node_costs(self, visits, costs):
        # Explicit ship/jump ties reproduce the original stable insertion order.
        for rank, (_, ship, jump, edge) in enumerate(sorted(visits, key=lambda v: v[:3])):
            if edge is not None:
                costs[ship][jump] = f32(self.p.variances[edge]*10.**min(rank, 10))

    def _reset(self, incumbent):
        self.traces = [self.trace(i, path) for i, path in enumerate(incumbent['paths'])]
        self.visits = {}
        self.costs = [[0.]*len(trace[1]) for trace in self.traces]
        for trace in self.traces:
            for node, visits in trace[0].items():
                self.visits.setdefault(node, []).extend(visits)
        for visits in self.visits.values():
            self._node_costs(visits, self.costs)
        self.base_report = incumbent

    def evaluate(self, paths, incumbent):
        p = self.p
        # encode/decode also defines zero termination and input validation. These
        # unusual proposals use the reference path rather than a different rule.
        if (len(paths) != p.n_ships or any(not path or path[-1] != p.destination
                or len(path)-1 > p.jump_limit or any(type(v) is not int or not 1 <= v <= p.n_nodes
                                                    for v in path) for path in paths)):
            return evaluate(p, p.encode(paths), self.n)
        if self.base_report is not incumbent:
            self._reset(incumbent)
        changed = {i for i, path in enumerate(paths) if path != incumbent['paths'][i]}
        traces = self.traces.copy()
        affected = set()
        for ship in changed:
            traces[ship] = self.trace(ship, paths[ship])
            affected.update(self.traces[ship][0])
            affected.update(traces[ship][0])
        costs = self.costs.copy()
        copied = set(changed)
        for ship in changed:
            costs[ship] = [0.]*len(traces[ship][1])
        for node in affected:
            visits = [v for v in self.visits.get(node, ()) if v[1] not in changed]
            for ship in changed:
                visits.extend(traces[ship][0].get(node, ()))
            for _, ship, _, edge in visits:
                if edge is not None and ship not in copied:
                    costs[ship] = costs[ship].copy()
                    copied.add(ship)
            self._node_costs(visits, costs)
        arrivals = [t[2] for t in traces]
        origin_errors, path_errors = sum(t[3] for t in traces), sum(t[4] for t in traces)
        variances = [sequential_sum(row) for row in costs]
        spread = f32(max(arrivals)-min(arrivals))
        fitness = [10000*max(variances), origin_errors, path_errors, f32(spread-f32(p.window))]
        return dict(fitness=fitness, feasible=origin_errors == path_errors == 0 and fitness[3] <= 0,
                    arrivals=arrivals, arrival_spread=spread, ship_variances=variances,
                    jumps=[len(path)-1 for path in paths], paths=paths)
