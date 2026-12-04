"""Deterministic allocation of route trials to the fleet's variance bottlenecks."""

POLICIES = ('bottleneck', 'round-robin')
NEAR_MAXIMUM_RATIO = .95
EXPLORATION_PERIOD = 10


def bottleneck_ships(variances):
    """Include tied and near-tied maxima; this threshold is a search heuristic."""
    maximum = max(variances)
    return [ship for ship, variance in enumerate(variances)
            if variance >= NEAR_MAXIMUM_RATIO * maximum]


def select_ship(variances, selections, iteration, policy='bottleneck'):
    if policy not in POLICIES:
        raise ValueError(f'Unknown ship policy: {policy}')
    if policy == 'round-robin':
        order = sorted(range(len(variances)), key=lambda i: -variances[i])
        return order[iteration % len(order)]
    pool = (range(len(variances)) if iteration % EXPLORATION_PERIOD == EXPLORATION_PERIOD-1
            else bottleneck_ships(variances))
    # Serve all near bottlenecks fairly, breaking equal service counts by cost.
    # Every tenth trial explores an underserved ship outside the active group.
    return min(pool, key=lambda i: (selections[i], -variances[i], i))


def empty_diagnostics():
    return dict(trials=0, generated=0, evaluated=0, accepted=0, rejected=0,
                unchanged=0, arrival_rejected=0, path_rejected=0,
                rejected_other=0, accepted_primary=0, accepted_plateau=0,
                individual_improvements_without_global_gain=0,
                individual_improvements_arrival_rejected=0,
                feasible_primary_candidates=0)
