# Wormhole Transportation Network optimization plan

Analysis date: 2026-12-04. Source revision: `4bd8262853a85fe94ce0ddb6a40c18f7d4535385`.

## 1. Findings and scope

The existing default search is reproducible and feasible under the supplied official evaluator. A fresh run reproduced the committed NPY and JSON submissions **byte for byte**, with objective **431.51475976628717**. The main opportunities are better temporal route search and coordinated improvement of the two worst ships. Increasing restarts alone does not remove the current search restrictions.

Ships 1 and 12 have almost equal costs. Improving ship 12 alone can lower the fleet score by at most **0.1107%** before ship 1 becomes the bottleneck. Both need attention. Rebuilding variance-only suffix trees consumes approximately **70% of profiled solver time**, making it the principal computational bottleneck.

No algorithm, source code, existing test, database, or committed result was changed. This document is the deliverable. Temporary replay outputs and synthetic evaluator fixtures were used for analysis and removed. Proposed improvements below have **not** been implemented or benchmarked on the real instance; expected gains are hypotheses, not measured percentages.

Repository coverage:

| Files | Role and findings |
| --- | --- |
| `wormhole_solver.py` | Database loading, sparse graph, encoding, standalone evaluator, fleet construction, CLI and result export; inspected in full. |
| `routing.py` | Randomized construction and local route improvement; inspected in full. |
| `spoc-2-wormhole-transportation-network-wormhole-transportation-network-1681920301841.py.txt` | Supplied official UDP; inspected in full and executed independently. References below call this file **UDP**. |
| `validate_official.py` | Executes the supplied evaluator after removing its global default-database instantiation; compares all four fitness components. It does not rewrite evaluator methods. |
| `npyio.py` | Standard-library numeric NPY reader/writer; supports the supplied NPZ, rejects pickle and malformed payloads. No optimization logic. |
| `tests/test_solver.py` | Nine solver/IO tests and one official comparison test with three revisit configurations. All 10 tests passed, with no skips. |
| `database (1).npz` | All seven arrays inspected; graph topology, statistics, origins and numerical conversions checked. |
| `results/solution.npy`, `results/submission.json`, `results/report.json` | Decision vectors agree; report agrees with replay and official evaluation. Runtime is the only report field differing between saved and replayed runs. |
| `README.md`, requirements files, `.gitignore`, tracked `.idea/` files | Documentation, dependency ranges, exclusions and IDE metadata reviewed. No additional solver implementation or optimization configuration. |

The installed environment, generated caches and Git internals are not additional algorithm implementations.

## 2. Official problem and graph

The [ESA problem description](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About) supplies the public specification. Executable details in this plan were checked against the local UDP, rather than inferred from the narrative. In particular, edge direction, negative offsets, source-node visit ordering and float32 arithmetic matter.

### Actual database

| Property | Measured value |
| --- | --- |
| Nodes | 10,000, contiguous IDs 1 through 10,000 |
| Directed edges | 1,998,600; no duplicate directed edges or self-loops |
| Density, excluding self-loops | Approximately 1.999% |
| Mean outdegree | 199.86 |
| Outdegree min / quartiles / max | 99 / 116 / 143 / 206 / 1,635 |
| Topology | Every directed edge has a reverse edge in this instance; all 10,000 nodes are reachable from the destination, so the graph is strongly connected. |
| Reverse-edge attributes | No reverse pair has identical means, exactly opposite means, or identical variances after float32 conversion. Reciprocal topology does not make costs symmetric. |
| Ships / allowed origins | 12 ships, 14 origins each; 168 distinct origins in total |
| Destination | Node 105, with outdegree and indegree 1,635 |
| Maximum jumps | 500 per ship, including the final edge to node 105 |
| Arrival window | 1 |
| Edge means, float32 | Approximately -0.002 to +0.002; 1,000,885 are negative, none zero |
| Edge variances, float32 | Approximately 0.000002596 to 0.00394137; all positive |
| Variance 1st / 50th / 99th percentiles | 0.000125958 / 0.00131992 / 0.00279285 |
| Mean/variance Pearson correlation | Approximately 0.00125; essentially no global linear association |

`edges` has shape `(1998600, 2)` and dtype int32. `meanvar` has the same shape and dtype float64 on disk. `origins` is `(12, 14)` int32, `delays` is `(12,)` float64; destination, jump limit and window are scalars. Both loaders convert means, variances and delays to float32 for evaluation.

Origins are comparatively high-degree nodes: their outdegrees range from 811 to 1,534. Search cost depends on the degrees of visited nodes, not just average degree. The first 300 node IDs also have higher average outgoing variance than IDs above 1,000, but this is an observed instance feature, not a formal graph constraint or a reason to prune those nodes categorically.

### Mathematical formulation

Let ship `i` follow a directed walk

`P_i = (v_i,0, ..., v_i,h_i)`, with `v_i,h_i = d`.

Each edge `e` has mean `mu_e` and base variance `nu_e > 0`; ship `i` starts with delay `D_i`. In real-arithmetic notation its expected arrival is

`A_i = D_i + sum(k = 0..h_i-1, mu_(v_i,k, v_i,k+1))`.

For each node, collect visits from **all ships**, including repeated visits by one ship. Sort by absolute expected visit time. Let `r_i,k` be the zero-based chronological rank of the visit at which edge `k` departs. Then

`p_i,k = 10^min(r_i,k, 10)`

`V_i = sum(k = 0..h_i-1, p_i,k * nu_(v_i,k, v_i,k+1))`

and the objective is

`minimize J = 10000 * max_i V_i`.

Constraints are:

1. `v_i,0` belongs to that ship's origin set `O_i`.
2. Every consecutive pair is an existing directed edge.
3. `h_i <= 500` through the chromosome representation.
4. `max_i A_i - min_i A_i <= 1`.

The evaluator returns `[J, number_of_bad_origins, number_of_bad_paths, maximum_pairwise_arrival_gap - window]`. The last entry must be nonpositive; the middle two must be zero. Objective and feasibility are separate. There is no additive objective penalty for infeasibility, and an infeasible vector may still have a small finite objective.

This is a coupled, hop-bounded routing problem with a signed temporal resource and chronological congestion costs. Ordinary shortest-path minimization of variance does not solve the synchronization requirement. A shortest-path method using means as nonnegative travel durations would also be inappropriate.

### Encoding

The chromosome contains 12 blocks of 500 integers, hence 6,000 entries. Each block stores the origin and intermediate nodes. The first zero terminates the stored portion; later entries are ignored. The UDP appends destination 105 automatically. A full nonzero block therefore encodes 500 edges, not 501. Explicitly storing the destination as the last waypoint normally creates an additional destination-to-destination edge, which is absent in this database.

See UDP `_chromosome_to_paths`, lines 396-437; `get_bounds`, lines 795-807; and local `Problem.encode/decode`, lines 82-108. The local encoder rejects overlength paths instead of silently truncating them as the UDP convenience converter does.

### Exact evaluator semantics

The following details were verified in UDP lines 439-553 and 614-668:

- Penalties attach to the **source node of the departing edge**, not the edge's target and not a global traversal counter. Different outgoing edges from a shared source still compete for chronological ranks.
- The first chronological visit has multiplier 1, the second 10, the third 100, and so on; the multiplier saturates at `10^10`, not the resulting variance or total objective.
- Each node's visits are sorted independently by time. With negative means, a later step along a route can occur earlier in time than an earlier step. Route order and construction order do not determine ranks.
- Stable sorting resolves exactly equal visit times by ship index, then jump index, because that is the insertion order. This affects which ship pays which multiplier.
- Terminal destination visits are recorded but have no departing edge and incur no direct variance cost. Sharing the final destination is therefore harmless for routes that do not also depart from it. Passing through the destination earlier can create costs there.
- There is no cooldown: widely separated visits still occupy successive ranks. A time gap alone does not remove a sharing penalty.
- Variance is accumulated from the penalized edge variances. It is not the variance of the 12 expected arrivals, a standard deviation, or a chance constraint. There is no covariance term in the evaluator.
- Synchronization constrains the spread, not a prescribed absolute arrival epoch. Ships can arrive at different times throughout an admissible interval; exact equality is unnecessary. There is no independent waiting-time decision variable.

Two different float32 recurrences must be preserved under the installed NumPy/NetworkX versions:

1. **Arrival constraints:** accumulate the path means with float32 rounding, then add the float32 initial delay and round again.
2. **Visit chronology:** start at the float32 delay and round after each mean addition.

These need not produce identical final times. In the saved solution, the largest difference between the final visit clock and constraint arrival is about `4.47e-7`. Multiplication of edge variance by its multiplier is rounded to float32, while ship totals accumulate in float64. Reordering sums or replacing these operations with a single double-precision sum can change constraints or tied visit order.

## 3. Existing search, step by step

### Loading and sparse representation

`Problem.load` (`wormhole_solver.py:39`) reads the NPZ without NumPy, sorts all edges by `(source, target)`, stores endpoints and edge statistics in compact arrays, and validates parameters. `Network` builds forward CSR-style adjacency and reversed edge indices. Edge lookup uses binary search within a source's sorted targets.

### Fleet initialization and synchronization

`solve` (`wormhole_solver.py:208`) uses a reproducible `random.Random(seed)` stream. Each restart starts a new fleet from scratch; previously good routes are not retained or repaired.

- Initial interval centre is the midpoint of the smallest and largest **initial delays**, approximately `-0.00175434351`.
- Restart 1 uses that centre. Later centres are independently sampled within `+/- 0.04 * window` of it.
- The interval is narrowed by `margin = max(1e-4, window * 2e-4)` at each end. Here the searchable width is `0.9996`.
- Ships are ordered by descending correction difficulty `max(lower-D_i, D_i-upper)`, perturbed by uniform noise in `[-0.015, 0.015]`.
- Once a route is improved, all its nodes except the destination are reserved for that ship.

The winning restart was restart 8. Its centre was approximately `-0.007868053668`, its interval was `[-0.507668053668, 0.491931946332]`, and construction order was ships `12, 1, 11, 2, 10, 3, 9, 4, 5, 8, 7, 6`.

This synchronization procedure chooses routes that change each ship's expected arrival; it does not shift ship delays after routing. Ships already inside the interval generally use short variance-minimizing suffixes. Ships outside it accumulate positive or negative offsets until a suffix reaches the interval.

### Initial route generation

For each ship, `Network.suffixes` (`wormhole_solver.py:137`) runs reverse Dijkstra with **positive base variance** as its weight, excluding previously reserved nodes. It produces one successor per node and computes that tree suffix's mean and hop count. Negative means do not invalidate this Dijkstra because means are not its weights.

`_construct` (`routing.py:69`) then tries 28 walks by default:

1. Cycle deterministically through the 14 allowed origins: `origins[attempt % 14]`. At 28 attempts there are two attempts per origin.
2. Copy the reserved-node mask and maintain a simple prefix with a double-precision clock and base-variance cost.
3. At each prefix endpoint, test the one stored suffix. Accept it only if its predicted arrival is inside the common interval, the full route meets the jump bound, and it does not intersect the prefix.
4. Otherwise choose the desired sign from the current prefix-plus-suffix arrival. Compute required offset progress per remaining hop using a randomized urgency in `[0.9, 1.2)`.
5. Scan outgoing edges and retain only unvisited, non-destination targets with usable suffixes whose edge mean makes sufficiently large progress in the desired direction.
6. Choose the smallest `variance / signed_mean_progress`, with multiplicative noise in `[1, 1.35)` after the first 14 attempts. The first attempt from each origin has no score noise, although urgency is still randomized.
7. Keep the cheapest completed route by **unpenalized, pre-improvement variance**. Positive variance allows safe pruning when prefix cost already exceeds the best completed cost.

This is a greedy walk with randomized choices across attempts, not a branching search. A promising alternative edge discarded at a prefix is not revisited within that walk.

### Route optimization

Only the winning constructed route is passed to `_improve_route` (`routing.py:17`). For at most three sweeps, it considers consecutive segments `a -> b -> c` and replaces them with either:

- `a -> c`, removing a node, or
- `a -> x -> c`, substituting an unused node.

It accepts only strict base-variance improvements whose double-precision arrival remains in the chosen interval and whose nodes do not intersect reserved routes or the current route. It never changes the origin, inserts a longer segment, jointly edits separated segments, or reroutes an already reserved ship. Three sweeps need not reach a full local optimum even within this neighborhood.

Finally, `evaluate` (`wormhole_solver.py:170`) checks the complete fleet using chronological visit penalties and float32-compatible arithmetic. Only a feasible complete fleet with lower minimax objective replaces the incumbent. A float32-infeasible completed fleet is discarded; there is no repair stage. Despite the README's broad wording, the exact fleet evaluator runs after fleet construction, not on every candidate walk or local edit.

## 4. Official requirements versus algorithm choices

| Feature | Official requirement / behavior | Current algorithm's additional choice |
| --- | --- | --- |
| Sharing nonterminal nodes | Allowed; chronological multipliers apply | Forbidden globally |
| Repeating a node in one route | Allowed within the jump budget; same ranking rule | Forbidden by visited mask |
| Temporal progress | Means may have either sign; no per-edge progress constraint | Greedy prefix steps must make sufficient progress in the currently desired direction |
| Arrival epoch | Any interval with spread at most 1 | Centre searched only near the midpoint of initial delays |
| Interval width | Up to 1, inclusive | Width 0.9996, with a rounding margin |
| Completion paths | Any valid suffix within the hop budget | One variance-only suffix per node per ship |
| Origins | Any of 14 allowed origins for each ship | Cyclic sampling; no adaptive origin allocation, and local search freezes the chosen origin |
| Ship interactions | Joint objective and chronology, no construction priority | Sequential reservation; earlier routes are frozen |
| Objective | Maximum penalized ship variance | Individual base variance during construction; true minimax comparison only for complete fleets |
| Local changes | No neighborhood restriction | Strictly improving two-edge replacements, three sweeps |
| Hop budget | At most 500 including the final edge | Greedy urgency reserves two hops; it does not use the exact next suffix length for progress feasibility |

The narrow interval margin is a numerical safeguard, not an ESA requirement. Disjointness is a useful conservative strategy because a second visit costs tenfold, but it excludes legal solutions. The data do not establish that sharing or cycles will improve the best score; they justify experiments rather than unconditional removal of the safeguard.

## 5. Reproducible baseline

### Environment and immutable inputs

Measured with CPython **3.13.5**, Windows **11 / 10.0.26300**, AMD64 Family 25 Model 117, 16 logical processors reported by Python. Validation packages: NumPy **2.5.5**, NetworkX **3.7**, Matplotlib **3.11.2**, Loguru **0.8.0**. Existing requirements specify ranges, not this exact environment. Pin these versions when comparing numerical behavior. The optimizer itself uses only the standard library.

SHA-256 digests:

| Artifact | SHA-256 |
| --- | --- |
| `database (1).npz` | `e256666a761b0f76234d43170196ab32901083382dbacdb4f8ea82b8e875f900` |
| UDP `.py.txt` | `2fbe1dd506a3d5989c97c05bc8533f5390b356820d158ce69927412d94ead098` |
| `results/solution.npy` | `49fdd352a5e0273b8cba1cb9c61a11879ec5726ad6de14336ce2220bf222d4f2` |
| `results/submission.json` | `22a718dddca2f3059efaf4ccfc95d069eb53e0a32eeeb3cc4182af306bad840b` |

The evaluator version established here is the supplied, hashed local artifact. This analysis does not claim that a remote submission service runs a byte-identical version.

### Commands

From the repository root, using the existing environment:

```powershell
git rev-parse HEAD
git status --short
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe validate_official.py results/solution.npy
.venv/Scripts/python.exe wormhole_solver.py --seed 42 --restarts 8 --attempts 28 --output results-baseline
.venv/Scripts/python.exe validate_official.py results-baseline/solution.npy
Get-FileHash results/solution.npy, results-baseline/solution.npy -Algorithm SHA256
Get-FileHash results/submission.json, results-baseline/submission.json -Algorithm SHA256
```

Use a fresh output directory to preserve the committed results. `validate_official.py` accepts NPY, not JSON. Equality of the decoded JSON vector with the NPY vector was separately checked during this analysis. `MPLCONFIGDIR` avoids attempts to use an unwritable global Matplotlib cache in restricted environments; it does not affect scores.

During this analysis the fresh output directory was `.analysis-baseline`, later removed because its submission files were identical to `results/`. The committed `results/` therefore remains the reproducible artifact. Its NPY was accepted by the actual UDP, and byte identity proves the replay uses that same decision vector.

### Observed results

| Measure | Result |
| --- | --- |
| Parameters | seed 42, 8 restarts, 28 attempts per ship |
| Objective | **431.51475976628717** |
| Fitness vector | `[431.51475976628717, 0, 0, -0.0006880760192871094]` |
| Arrival spread | `0.9993119239807129` |
| Maximum jumps | 299; 201 below the official maximum |
| Total nonterminal visits | 1,128, all at distinct nodes; every charged multiplier is 1 |
| Replay runtime, including load | **91.1526373 seconds** on this run |
| Historical report runtime | 62.4088624 seconds; not a new measurement |
| Improving restart objectives | restart 1: 437.710545; restart 3: 434.080069; restart 8: 431.514760 |
| Replay comparison | NPY and JSON byte-identical; report identical except elapsed time |
| Tests | 10 passed, including the official comparison test; no skips |

Runtime is one observation, not a controlled median or a claim of a regression against the older report. No multi-seed score distribution was measured.

Ship numbers below are one-based for readability; encoded blocks are in the same order:

| Ship | Float32 initial delay | Chosen origin | Jumps | Official arrival | Penalized variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | -0.951439917 | 187 | 286 | -0.507268488 | 0.043103693901 |
| 2 | -0.770228803 | 41 | 173 | -0.506822944 | 0.026300763077 |
| 3 | -0.605278552 | 262 | 68 | -0.507492304 | 0.010542153757 |
| 4 | -0.418007672 | 180 | 2 | -0.418974698 | 0.001692032034 |
| 5 | -0.286929339 | 188 | 2 | -0.286434591 | 0.001786263485 |
| 6 | -0.096152961 | 271 | 2 | -0.098442242 | 0.001769942348 |
| 7 | 0.108732700 | 236 | 1 | 0.110474728 | 0.001651878818 |
| 8 | 0.228900999 | 9 | 2 | 0.226609066 | 0.001676387445 |
| 9 | 0.478475273 | 185 | 3 | 0.479322821 | 0.001875746806 |
| 10 | 0.623666763 | 184 | 88 | 0.491819590 | 0.015090561221 |
| 11 | 0.793721795 | 170 | 202 | 0.491369158 | 0.030892854154 |
| 12 | 0.947931230 | 206 | 299 | 0.490972281 | 0.043151475977 |

### Independent evaluator probes

Additional temporary fixtures were evaluated by both implementations without altering either evaluator:

| Probe | Official observation |
| --- | --- |
| Twelve distinct origins with zero-mean edges of variance 0.001 to one destination | Score `10.000000474974513`; terminal sharing creates no penalty. Delays -0.5 and +0.5 are feasible at window 1, with residual exactly zero. |
| Nonzero payload after the first zero in each block | Fitness unchanged; confirms first-zero termination. |
| Twelve tied visits to source 1, followed by edge `1 -> 2` of variance 0.003 | Feasible, score `300000000000`; chronological ranks 10 and 11 have the same capped multiplier. |
| Twelve routes `1 -> 3 -> 1 -> 2`, with means -0.2, +0.1, +0.04 and variances 0.002, 0.001, 0.003, all delays zero | Feasible despite revisits and backward time; score `600000000000`. The second visit to node 1 occurs before the first in absolute time. |
| A cheap route that begins by moving away from the target time | Officially feasible with score about 30; the current constructor chooses a monotone alternative scoring about 210 on this fixture. Details below. |

The last fixture isolates a search restriction, not a measured improvement on the real database. It has destination 15, jump limit 5, window 1, ship 1 origin 1 and delay -1.5. Other ships start at distinct nodes 4 through 14 with delay zero and use direct zero-mean edges to 15, each with variance 0.001. Ship 1's edges are:

| Edge | Mean | Variance |
| --- | ---: | ---: |
| 1 -> 15 | 0 | 0.0001 |
| 1 -> 2 | -0.1 | 0.001 |
| 2 -> 3 | +0.6 | 0.001 |
| 3 -> 15 | 0 | 0.001 |
| 1 -> 3 | +0.5 | 0.02 |

For interval `[-1, 0]`, `_construct` with 28 attempts and seed 42 chooses `1 -> 3 -> 15` at variance approximately 0.021. `1 -> 2 -> 3 -> 15` is valid at variance approximately 0.003, but the first negative edge is excluded while seeking positive correction. The variance-only suffix at node 1 is the direct, temporally infeasible edge to 15, so it does not rescue that alternative.

### Discovered evaluator compatibility limitation

The standalone evaluator agrees on the supplied instance and all existing tests. It is **not universally identical** to the UDP on replacement databases.

With the installed NumPy, UDP `window_ic = gaps - self.window` performs subtraction in float32, including conversion of a nonrepresentable window to float32. Local `evaluate` computes `f32(spread - problem.window)` after a Python double subtraction. A temporary fixture with window `0.6`, zero-mean edges, and delays `0` and `0.6` yielded:

- Official residual: **0**, feasible.
- Standalone residual: **2.3841858265427618e-8**, infeasible.

Even an interior gap of 0.5 at window 0.6 differs: official residual is approximately `-0.100000023842`, versus local `-0.100000001490`. This initially triggered the comparison's `atol=1e-8` assertion. The mismatch is absent for the supplied exactly representable window 1; no baseline fitness correction is needed. A future generalization should reproduce the official subtraction, with a regression fixture for this boundary.

Other unexercised replacement-database assumptions: the local loader requires positive finite variances and numbered nodes within `max(node_id)`, whereas UDP bounds use the number of graph nodes; duplicate edges would be resolved differently by local first-match lookup and NetworkX's last assigned attributes. The actual database has positive variances, contiguous IDs and no duplicates, so these are portability limitations, not current score blockers.

## 6. What most limits the score

1. **Myopic temporal routing.** A local edge's variance/progress ratio ignores the quality of the graph reached afterward. Useful cheap bridges, small-progress edges and temporarily opposite-sign edges are excluded. One variance-only suffix cannot represent the range of efficient mean/variance/hop tradeoffs.
2. **Very small optimization neighborhood.** Two-edge edits cannot replace a long inefficient detour, exchange origins, add a useful bridge, or combine two timing changes that are infeasible separately but feasible together. Keeping only the cheapest raw candidate before improvement can discard the candidate with the best improved cost.
3. **No fleet repair or minimax search.** Earlier reservations never change. A non-bottleneck ship cannot accept a slightly more expensive route to free useful nodes for a bottleneck ship. A failed late construction loses the entire restart.
4. **Limited exploration.** Each origin receives only two walks per restart. Much of the first 14 attempts is deterministic, and every restart discards earlier route discoveries. There is no persistent candidate pool, adaptive sampling, elite reuse or targeted search on ships 1 and 12.
5. **Hard disjointness.** Every reserved node is unavailable regardless of the cost of its outgoing edge or the variance slack of the ship that would pay a later-visit multiplier. This may matter, but the real-instance gain remains unmeasured.
6. **Fixed narrow epoch search.** The initial-delay midpoint is a proxy for balancing route costs, not an optimized rendezvous epoch. However, the saved worst two costs are already almost balanced, so changing only the centre is unlikely to be the largest immediate gain.
7. **Numerical approximation during search.** Candidate checks use double-precision clock arithmetic, whereas acceptance uses float32 behavior. The present 0.0002 per-side margin is ample relative to the observed rounding drift, but it does not constitute a guarantee for arbitrary data.

The hop limit is important to the problem, but the current winning routes do not hit it. Initial extreme delays differ by about 1.899371147. At least one extreme ship must therefore compensate by approximately `(1.899371147 - 1)/2 = 0.449685574`. Since an edge provides at most about 0.002 of correction, at least one ship needs roughly **225 jumps even under ideal temporal progress**. Hundreds of jumps are structurally expected; merely minimizing hop count is not the objective, and a longer route can use much cheaper edges.

Conversely, ignoring synchronization, sharing and hop constraints gives an independent minimum-base-variance route lower bound of about **17.69942348** on the fleet score. It is far below 431.51 and too weak to establish a useful optimality gap. There is no evidence here that the baseline is near globally optimal.

The following ceilings are conditional facts, not predicted gains: holding every other route fixed, perfect improvement of ship 12 can reduce the score only to ship 1's score **431.03693901**. Improving both ships 1 and 12 can reduce it only as far as ship 11's current score **308.92854154**, a maximum possible reduction of 28.4083% before additional routes must change. Finding feasible improvements of that size is not established.

## 7. Computational bottlenecks

A separate `cProfile` run used the unchanged API with seed 42, **one restart**, and 28 attempts. It reproduced restart 1's score, **437.71054453827674**. Profiling covered `Problem.load` and `solve`, excluding interpreter/import startup and CLI file export. The profile had approximately 25.99 million calls and 25.493 seconds total; profiler overhead means these timings should not be substituted for the unprofiled baseline.

| Component | Calls | Cumulative seconds | Interpretation |
| --- | ---: | ---: | --- |
| Database load | 1 | 7.127 | Sorting 1,998,600 Python keys and making arrays dominates startup. |
| `solve`, including components below | 1 | 18.366 | One full fleet restart. |
| `Network.suffixes` | 12 | 12.771 | About 69.5% of solver time; dominant hotspot. |
| `_construct` | 12 | 4.286 | About 23.3% of solver time; scans adjacency for greedy progress candidates. |
| `Network.__init__` | 1 | 1.193 | About 6.5% of solver time. |

All remaining work inside `solve`, including local improvement and evaluation, occupies only about 0.12 profiled seconds in this run. Faster final evaluation alone will not materially accelerate the current disjoint construction search.

At default settings, 8 complete restarts require **96 suffix trees**. Each tree can scan approximately two million edges, then sort nodes by distance and recover suffix means/hops. Construction additionally scans outgoing adjacency on each attempted step; suffix verification scans adjacency again to recover costs even though successors are already known.

Asymptotically:

- Loading: `O(E log E)` sorting and `O(E)` numeric validation/copying.
- Sparse graph construction: `O(E + N)`.
- Each suffix tree: approximately `O((E + N) log N)` with a heap, plus node sorting and edge lookups.
- Walk construction: roughly `O(attempts * hops * visited_outdegree)` per ship, with pruning and early completion.
- Local edits: roughly `O(3 * route_hops * outdegree * log(outdegree))` for replacement checks.
- Complete evaluator: proportional to used route edges plus per-node visit sorting; it does not scan the whole graph when given an existing `Network`.

The five principal edge arrays, including reversed edge indices, need about **38.1 MiB** of raw storage. During the unprofiled replay, Windows reported a process peak working set of approximately **401 MiB** and a later working set around **62 MiB**, consistent with temporary sorting allocations. This was an OS observation, not a controlled memory benchmark. The NetworkX official evaluator has substantially greater object overhead per edge; no precise peak-memory measurement was made for it.

Performance opportunities, in order:

1. Implement or compile the suffix scans and heap operations more efficiently; retain successor edge IDs and suffix costs instead of recovering them repeatedly.
2. Load and index the graph once across experiments. Consider a preprocessed cache validated against the database hash to avoid repeated Python tuple sorting.
3. Precompute unrestricted admissible lower bounds; investigate exact dynamic repair of shortest paths as reserved nodes change. **Blindly reusing a tree after new reservations is incorrect.** An unrestricted tree is a lower bound or proposal, not automatically a valid blocked suffix.
4. Move hot construction loops to compiled code only after preserving float32 evaluation and reproducible random-stream behavior. Parallel independent restarts can use multiple cores, but memory duplication, process startup and deterministic incumbent tie-breaking must be measured. This is a future implementation option; no parallel agents or solver modifications were used for this analysis.

## 8. Ranked improvement candidates

Expected gain below means relative potential on this repository's baseline, not a benchmark result. Complexity describes engineering effort; computational cost describes incremental search work before any speedups. Rankings combine likely gain and practicality, rather than assuming that the most general formulation should be implemented first.

| Priority | Improvement | Expected score benefit | Implementation complexity | Computational cost |
| ---: | --- | --- | --- | --- |
| 1 | Bottleneck-focused large-neighborhood search: retain a fleet, destroy and reroute segments of ships 1 and 12; include conflicting reservations when useful | High potential; directly targets the two score-setting routes | Medium | Medium, controllable by segment length and candidate budget |
| 2 | Keep a diverse route pool per ship; improve multiple candidates before selection; adapt attempts toward promising origins | Medium to high; avoids throwing away useful alternatives and improves restart reuse | Low to medium | Low to medium; top-k improvement is cheaper than expanding every candidate |
| 3 | Add temporal lookahead / bounded beam search with multiple mean-cost-hop suffix choices, including nonmonotone bridges | High potential; addresses the central greedy limitation | Medium to high | Medium to high; beam and label caps are essential |
| 4 | Coordinate route selection and reservation repair using minimax cost caps; permit slack ships to reroute | Medium to high, especially once bottlenecks encounter scarce nodes | Medium to high | Medium with a restricted route pool; high with unrestricted joint search |
| 5 | Adaptive interval-centre optimization and route-order trials around good fleets | Low to medium alone; more useful after route costs change | Low to medium | Low to medium; reuse pools rather than reconstructing everything |
| 6 | Controlled shared-node moves with exact chronological rescoring; postpone repeated-node cycles | Uncertain, potentially meaningful; default penalties are severe | High | Medium to high because visit-rank changes affect multiple routes |
| 7 | More seeds, restarts and adaptive walk allocation with unchanged neighborhoods | Low to medium, with diminishing returns | Low | Approximately linear in added search |
| 8 | Numerical compatibility fixes and tighter, justified rounding margins | No direct baseline gain established; improves correctness and avoids lost candidates | Low | Negligible to low |
| Enabler | Optimize suffix-tree runtime, graph loading and data access | No score change at identical search decisions; enables more useful search per second | Medium | Lower runtime; extra dependencies optional |
| Research | Hop-bounded relaxations, Lagrangian bounds, and a restricted path-selection master problem | Uncertain direct gain; valuable for diagnosis, bounds and better route proposals | High | High unless graph/path sets are restricted |

### Concrete design for the first changes

**Bottleneck-focused improvement.** Start from the saved feasible fleet. Select both current worst ships, not just ship 12. For a segment of a route, preserve its endpoints and search for a cheaper replacement under the route's remaining hop budget and the arrival interval permitted by the other ships. Allow 3-20-edge removals, alternative entry points, and paired edits whose temporal changes compensate. Use beam search or randomized reconnects with variance lower bounds. Retain feasible incumbents and use bounded exploration of temporarily worse intermediate routes to escape the current strict local optimum.

When replacing ship `i` alone, the official spread constraint permits its new arrival throughout

`[max(other arrivals) - window, min(other arrivals) + window]`,

provided the other ships are themselves synchronized. This can be wider than the old, fixed construction interval. Recheck float32 feasibility before acceptance. When multiple ships change, optimize or rescan a common interval jointly.

**Candidate retention.** Keep candidates diverse in arrival, origin and node use, not just base variance. Apply improvement to the best few raw candidates and selected diverse candidates, then rank their improved versions. Persist these pools across restarts. Initially keep the no-sharing restriction to isolate the gain from stronger search; it is not necessary to redesign penalty handling in the first implementation.

**Fleet minimax repair.** For a candidate fleet, use a variance cap `z`. A lower-variance ship may accept a worse route if it stays below `z` and frees nodes for a worse ship. Try swaps of route order and remove/reinsert small groups rather than rebuilding 12 routes after every failure. Use the sorted ship-cost vector as a tie-break or a secondary search guide on minimax plateaus; keep `max(V_i)` as the acceptance/reporting objective.

**Controlled sharing.** Begin with isolated shared nodes where even a tenfold departing-edge cost is inexpensive. A lower-slack ship can benefit if another route has room to pay that multiplier. Full chronological evaluation is mandatory: a newly earlier visit may increase the cost of an unchanged ship. Repeated cycles are lower priority because every iteration revisits multiple sources and quickly incurs large multipliers. Preserve a disjoint incumbent as the fallback.

## 9. Mathematical improvements and their limits

### Signed-resource path search

Represent a route label by node, hop count, accumulated mean, variance, and enough history to enforce whatever simplicity/sharing policy is active. Use multiple temporal/cost labels or a bounded beam rather than a single variance-only successor.

Important cautions:

- Earlier time does not automatically dominate later time: both positive and negative means are available, and feasibility is an interval. A conventional nonnegative-resource dominance rule can incorrectly remove useful labels.
- If simple paths are enforced, different visited-node sets affect future feasibility. Comparing only time and cost is a heuristic unless that dependence is handled.
- A dense hop/time DP is impractical at full scale. With 500 hops, 10,000 nodes and just 2,000 time bins, the full table contains **10 billion labels per ship**, and a naive transition scan costs about `500 * 1998600 * 2000`, nearly two trillion edge-bin relaxations per ship. Rolling layers save storage but not that work. Use sparse labels, corridors, beam caps and coarse-to-fine refinement.
- Time discretization can lose feasible routes or invent feasibility. Use it to generate proposals and always validate the exact chromosome.
- The progress heuristic should account for `mu(edge) + suffix_mean(next) - suffix_mean(current)` and the actual next suffix hop count, rather than treating the edge's mean and a fixed two-hop reserve as a full prediction. This remains heuristic if only one suffix is stored.

### Lower bounds and Lagrangian proposals

For a trial interval `[L, L+W]`, ship `i` needs an edge-mean sum in `[a_i, b_i] = [L-D_i, L+W-D_i]`. Ignore sharing penalties and relax simple paths to hop-bounded walks. For any multiplier `lambda`, define

`q_i(lambda) = min_(allowed-origin-to-destination walks, hops <= 500) sum_e (nu_e + lambda * mu_e)`.

Then

`LB_i(lambda) = q_i(lambda) - max(lambda*a_i, lambda*b_i)`

is a real-arithmetic lower bound for that ship's unpenalized interval-constrained cost. Maximizing it over multipliers can provide a stronger bound than variance-only shortest paths and generate useful mean/variance tradeoff routes. For a fixed common interval, `10000 * max_i LB_i` bounds the fleet optimum of that relaxation. A bound at one chosen interval is **not** a bound on the unrestricted-epoch optimum; interval optimization or a covering argument is still required.

The reweighted edge costs can be negative and can create negative cycles. Ordinary Dijkstra is therefore unsafe for this relaxation. Use hop-bounded dynamic programming or another method that explicitly handles negative weights and the 500-hop limit. Certifying a bound against the official finite-precision objective also needs rounding-error allowances; a real-arithmetic relaxation should not be advertised as a rigorous machine-arithmetic certificate without them.

### Restricted route-selection master

For precomputed disjoint-route candidates, store each candidate's exact arrival, base variance and node usage. A mixed-integer master can select one candidate per ship, minimize an epigraph `z` bounding each selected variance, choose a common interval start `L`, and restrict each nonterminal node to at most one selected route. This addresses the sequential reservation bias while retaining a manageable candidate set.

The master solves only the restricted candidate problem and conservative no-sharing model, not the complete official problem. Supporting sharing requires chronological, route-dependent costs; static additive candidate costs are then insufficient. A practical alternative is pool-based fleet search with the existing full evaluator and conflict-aware repair.

## 10. Proposed implementation and validation sequence

1. **Preserve this baseline.** Keep the source revision, hashes, exact environment and existing artifacts. Add durable experiment metadata and official boundary fixtures when implementation starts, including the discovered window-0.6 case. No such source changes were made for this analysis.
2. **Remove wasted search effort.** Retain candidate pools, improve top-k/diverse candidates, and add targeted multi-segment reconnects for both worst ships. Compare this against unchanged search at equal wall-clock budgets.
3. **Add temporal alternatives.** Introduce bounded lookahead/beam labels and nonmonotone connectors. Sweep beam widths and temporal resolutions. Measure candidate diversity, success rates and realized variance per net correction.
4. **Coordinate the fleet.** Add remove/reinsert repair, alternative origin/order trials, and common-interval updates. Use cheap path-pool selection before considering a general integer formulation.
5. **Accelerate measured hotspots.** Benchmark suffix-tree and loading changes. Separate decision-preserving speedups from algorithm changes so score gains per second can be attributed correctly.
6. **Experiment with sharing and bounds.** Enable exact chronological rescoring for controlled overlap only after the disjoint search is stronger; investigate relaxations to assess remaining headroom.

For each future experiment record database/evaluator hashes, code revision, exact package versions, seed, parameters, elapsed wall time, peak memory when available, all four fitness components, per-ship costs, arrivals, hop counts, and incumbent score versus time. Compare matched seeds such as `0, 1, 2, 3, 4, 42` and report feasible-run count plus median/best score at a fixed budget. Include preprocessing and warm-start costs explicitly; report warm and cold timings separately if a graph cache is introduced.

Use the official UDP to accept every published best chromosome and independently verify its JSON vector and 6,000-entry bounds. Keep full numerical comparison of all four fitness components, not just the scalar objective. Future meaningful regression cases should cover exact arrival-window equality, tied visits, negative-time revisits, shared outgoing sources, terminal-only sharing, capped multipliers, exactly 500 jumps, first-zero termination, nonrepresentable windows, invalid origins and directed edges. Existing tests cover several of these; the additional cases are recommendations, not tests added in this analysis.

To reproduce the profiling workload from the CLI, with minor extra CLI/export overhead:

```powershell
.venv/Scripts/python.exe -m cProfile -s cumulative wormhole_solver.py --seed 42 --restarts 1 --attempts 28 --output results-profile
```

Source anchors for review: `wormhole_solver.py:39` (load), `:111` (graph), `:137` (suffixes), `:170` (local evaluator), `:208` (search); `routing.py:17` (local edits), `:69` (constructor); UDP `:396` (decoding), `:439` (arrival arithmetic), `:469` (chronology), `:509` (variance accumulation), `:555` (constraint evaluation); `validate_official.py:18` (unaltered class loading and comparison).
