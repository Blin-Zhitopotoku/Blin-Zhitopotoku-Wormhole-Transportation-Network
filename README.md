# Wormhole Transportation Network solver

A Python heuristic solver for [ESA's SpOC 2 Wormhole Transportation Network challenge](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About), using the supplied database and official evaluator.

## The problem

Find routes for 12 ships through a directed network of 10,000 black holes and approximately two million wormholes. Each ship has allowed starting nodes and an initial time offset. Every wormhole adds a temporal offset, which may be negative, and a positive variance.

A feasible fleet must satisfy three requirements:

- Start at one of that ship's allowed origin nodes and follow existing directed edges.
- Reach the common destination in at most 500 jumps, including the final jump.
- Keep the difference between the earliest and latest expected arrivals at or below 1.

A ship's expected arrival is its initial offset plus its traversed edge means. Negative means help compensate for initial delays. The objective is to minimize the worst ship's accumulated variance:

`score = 10000 * max(ship variances)`

Lower scores are better. This is a minimax objective: improving a cheap route alone may leave the fleet's score unchanged.

Shared black holes and repeated visits are allowed. At each black hole, visits from all ships are ordered by expected visit time. Departing edges receive variance multipliers of 1, 10, 100, and so on, capped at `10^10`. These penalties change uncertainty, not expected arrival times. Changing one route can therefore change the costs of other ships.

## The algorithm

The solver improves an existing feasible fleet using local search or adaptive Large Neighborhood Search (LNS):

1. Load the graph into compact sparse arrays and reproduce the official evaluator's numerical rules.
2. Focus search on ships with the largest variances, while occasionally exploring other ships. Derive each ship's permitted arrival interval from the rest of the fleet.
3. Propose route changes using local polishing or bounded beam search, respecting directed edges, jump limits and arrival constraints.
4. Reevaluate the complete fleet, including interactions between ships. Accept feasible improvements, allowing secondary cost reductions when the main score is unchanged.
5. Validate accepted incumbents with ESA's evaluator before saving them. Retain the loaded feasible solution as a fallback throughout warm optimization.

**Local search** tries small shortcuts and reconnections. **Adaptive LNS** replaces larger route sections and selects operators according to observed improvements. Its default pool combines local search with 5-, 10- and 20-edge repairs. Whole-route and two-ship repairs are available through `--lns-operators`; see the [LNS documentation](LNS_OPTIMIZATION.md).

From-scratch construction uses randomized walks and variance-weighted shortest suffixes to build synchronized routes. It reserves other ships' nodes to avoid sharing penalties. This is a search heuristic, not an official constraint. An experimental sharing operator was retired after unsuccessful benchmarking.

NumPy beam expansion and cached route calculations improve throughput. Evaluation follows ESA's float32 rounding and sequential cost accumulation. The search is stochastic and does not guarantee global optimality.

## Run

With Python 3.11 or newer:

```bash
python -m pip install -r requirements-validation.txt
python wormhole_solver.py --search-mode lns --max-runtime 600
```

This loads `results/solution.npy` and searches for 600 seconds; setup and final validation take additional time. Omitting `--search-mode lns` selects local search.

For an independent experiment, add `--output results-experiment` and choose a fresh directory. Use `--seed 42` to set a new search's random seed.

To resume:

```bash
python wormhole_solver.py --resume results/checkpoint.json --max-runtime 600
```

Resume restores routes, the random stream and adaptive history. `--initial-solution PATH` starts a new search from another feasible NPY solution.

To construct a fleet from scratch, use a fresh experimental directory:

```bash
python wormhole_solver.py --from-scratch --restarts 8 --attempts 28 --seed 42 --max-runtime 120 --output results-new
```

Construction may exhaust its budget without finding a feasible fleet. It uses the internal evaluator; the command below provides an independent ESA check.

Other options include `--database PATH`, `--checkpoint-interval SECONDS`, and `--workers N`. One worker is the default; more workers have not consistently improved scores. Run `python wormhole_solver.py --help` for all options.

## Results and checkpoints

Warm optimization writes the following artifacts:

| File | Contents |
| --- | --- |
| `solution.npy` | The 6,000-integer decision vector for the supplied instance |
| `submission.json` | The challenge submission format |
| `report.json` | Fitness, per-ship variances, arrivals, routes and search statistics |
| `checkpoint.json` | Routes, random state and search history for resuming |
| `verification.json` | Official fitness and file hashes for permanent results |

Each ship has a fixed 500-integer block. It stores the origin and intermediate nodes, followed by zero padding; the final destination is implicit. Reported routes include the destination for readability.

Permanent results in `results/` are replaced only by a strictly better official score. Experimental directories also save secondary improvements and periodic checkpoints. Atomic checkpoint writes support recovery after interruption. Ctrl+C validates and saves the best incumbent under these rules. Nothing is submitted to ESA automatically.

## Validate and test

```bash
python validate_official.py results/solution.npy
python -m unittest discover -s tests -v
```

ESA returns `[score, invalid origins, invalid paths, arrival spread - window]`. Feasibility requires zero origin/path errors and a nonpositive final entry. Tests cover routing, synchronization, shared/repeated visits, ESA agreement, checkpoints and workers.

## Project layout and further reading

`wormhole_solver.py` is the entry point and graph model. `routing.py` constructs routes, `lns.py` implements repairs, and `warm_start.py` manages optimization and checkpoints. `incremental_evaluation.py` and `official_validation.py` handle scoring and ESA comparison.

Detailed investigations and historical benchmark results are in [LNS design and benchmarks](LNS_OPTIMIZATION.md), [performance analysis](PERFORMANCE_REPORT.md), and [controlled-sharing investigation](CONTROLLED_SHARING.md).
