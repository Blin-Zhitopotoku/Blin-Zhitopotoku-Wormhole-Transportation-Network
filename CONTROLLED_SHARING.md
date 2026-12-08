# Investigation of shared black holes

Date: 2026-12-07. Lower objective values are better.

**Decision:** sharing is legal, but the tested optional LNS operator is not
retained in the active solver. It produced occasional useful moves, yet had a
higher mean final score and lost 7 of 10 held-out comparisons. The evaluator
correction, feasibility guard, regression tests and experiment evidence remain.

## Official rules and the solver restriction

The [ESA challenge specification](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About)
explicitly defines the cost of subsequent visits by any ship. Sharing a black
hole, using different outgoing edges from the same hole, and returning to a hole
on the same ship are legal. There is no node-disjointness constraint.

The supplied `spoc-2-*.py.txt` evaluator is the executable reference used here.
Its `_evaluate` checks allowed origins, directed edges and the arrival window;
chromosome bounds and fixed block lengths enforce the node and jump limits.
`_compute_variances` explicitly orders every visit, including repeats, across
the whole fleet. `_accumulate_variances` then charges the departing edges.

Disjointness is a heuristic introduced by this repository. `routing._construct`
and `routing._improve_route` use blocked/visited masks. `warm_start.WarmSearch.step`
reserves other ships' nodes. `lns.blocked_except`, segment-repair forbidden sets,
and sequential multi-ship repair impose the same restriction. The reference
`wormhole_solver.evaluate` and incremental `FleetEvaluator` already support
shared nodes. The restriction reduces the search space and avoids costly
penalties; it is not a requirement on a submitted solution.

## Exact penalty and timing model

For ship i at route step j, let b(i,j) be the source black hole and v(i,j) its
outgoing edge's base variance. A visit has expected time

```
t(i,j) = delay(i) + sum of edge means before step j
```

At each node, sort **all visits**, not distinct ships, by time. Negative edge
means mean that a later route step can precede an earlier step in this order.
ESA uses a stable sort: equal times retain ship index, then route step order.
With zero-based rank r(i,j), the mathematical cost is

```
multiplier(i,j) = 10 ** min(r(i,j), 10)
V(i) = sum_j v(i,j) * multiplier(i,j)
J = 10000 * max_i V(i)
```

The first visit has multiplier 1; subsequent visits have 10, 100, ..., 10^10.
The **multiplier**, not the variance or objective, is capped. Visits to a node
affect departures from that node, including departures along different edges;
incoming edges are charged according to visits at their own source. A final
destination visit participates in ordering but has no departing edge to charge.
Ordinary common terminal arrivals therefore add no cost.

Inserting an earlier visit raises an existing rank r below 10 to r+1. Its
additional cost is `9 * 10**r * v`; ranks already at 10 or above do not increase.
Several insertions can raise a cost by several powers of ten. Removing visits
reverses these changes. Changing one route's means can reorder its visits at
every preserved downstream shared node, so pricing only newly inserted nodes
or only the edited ship is incorrect. Minimizing one ship's cost can worsen J.

Penalties do not change edge means. Only route edits change expected arrivals.
All affected costs and the complete fleet's arrival spread must be recomputed
before selecting a feasible incumbent. Feasibility requires allowed origins,
existing directed edges including the final edge, integer IDs in bounds, no
more than `jump_limit` jumps including the final edge, and
`max(arrivals)-min(arrivals) <= window`.

The implementation also follows ESA's numerical operations:

* Edge means, variances and ship delays are float32.
* Visit clocks start from the float32 delay and round to float32 after every
  edge. Arrival means are accumulated separately from zero, rounding after each
  edge, before adding the delay and rounding again. These expressions are
  mathematically equivalent but can round differently.
* Each multiplied variance is rounded to float32, then added in route order
  to a float64 ship cost. Arrival spread and the window constraint use float32.
* Python 3.12+ uses improved summation for `sum(float)`. This investigation
  exposed a one-ulp difference against ESA on a sharing fixture. Both internal
  evaluators now use explicit sequential addition, matching ESA's operation
  order, including when small costs accompany very large penalties.

## Experimental neighborhoods

The investigated `sharing` LNS operator permitted a single added shared/repeated
node per repair and at most three visits to that added node. These caps are
search heuristics, not official constraints. Short repairs replace 1--3 edges
by two edges through a previously visited node. Broader repairs relax the
other-ship exclusions in the existing bounded 5/10/20-edge reconstruction and
retain proposals introducing one shared node. The short repair is used every
fourth call and on routes too short for the broader neighborhoods.

Raw edge costs guide generation only. Candidate arrivals are recomputed;
the complete fleet was scored with chronological penalties. Incremental scoring
rebuilds visits at the union of all nodes on the old and new changed routes,
copies and updates every affected ship's cost ledger, then sums complete costs
in route order. This covers simultaneous route changes and untouched ships.
The best candidate must improve `(J, descending sorted ship costs)` and pass
ESA before commitment. Malformed or overlong proposals are rejected rather
than truncated. The experimental checkpoint operator lists and worker state
supported opt-in, resumption, and explicit disabling. The archive contains the
tested implementation and its operator-specific tests; the active solver has
no `sharing` operator or associated configuration after the retention decision.

## Validation and benchmark protocol

`tests/test_sharing.py` covers source-node rather than edge-use penalties,
different outgoing edges, negative-time revisits, tied visits within and across
ships, the exponential multiplier and cap, insertion/removal affecting two
untouched ships, downstream reordering, beneficial and harmful sharing,
multi-ship candidate changes, encoding constraints, and worker/resume validation
of an already shared incumbent. The archived experimental tests additionally
cover bounded repairs and opt-in/out. Randomized fixtures include intermediate destination visits.
They compare both internal evaluators against unmodified ESA code, checking
all four fitness entries, every ship variance and every arrival time.

The benchmark uses the same fixed initial fleet for each arm, rotates arm
order across seeds, and gives both arms equal search budgets. Generation,
candidate scoring, accepted-move ESA checks and checkpoint writes count against
search time. Initial setup and final ESA verification are extra. Cooperative
deadline overruns are recorded. Source text/hashes, environment, all improved
incumbents, ship cost audits, histories and final solutions are archived under
the ignored benchmark directories. Existing result artifacts are hashed and
checked for preservation. Results, hashes, sharing-move histories, exact ESA
comparisons, and the experimental source/test snapshots are retained in
[CONTROLLED_SHARING_RESULTS.json](CONTROLLED_SHARING_RESULTS.json).

## Measured results and retention decision

| Experiment | Seeds | Seconds per arm | Standard LNS mean | Sharing LNS mean | Sharing wins/ties/losses |
| --- | --- | ---: | ---: | ---: | --- |
| Short repair, current saved fleet | 0--2 | 15 | 320.923272 | 320.923272 | 0 / 3 / 0 |
| Broader repair, current saved fleet | 3--5 | 20 | 320.923272 | 320.923272 | 0 / 3 / 0 |
| Fresh-constructor pilot | 6--8 | 20 | 407.018351 | 399.903867 | 2 / 0 / 1 |
| Fresh-constructor held-out study | 10--19 | 20 | 396.945945 | 403.272688 | 3 / 0 / 7 |

The saved fleet's starting objective was **320.9232724566391**. Neither sharing
variant improved it. To avoid evaluating only a heavily polished fleet, a
second fixed input was generated with the existing constructor: seed 42, two
restarts, 28 attempts, 60-second limit. Its objective was
**437.71054453827674**. Both arms started from exactly that same chromosome,
not from the other arm's improvements. Pilot gains were not fed into the
held-out study. Strategy settings were fixed before seeds 10--19.

On the ten held-out pairs, sharing finished **6.326743** worse on average
(about **1.59%**). The two-sided sign-test p-value is **0.34375**: this is not
evidence of a general performance difference, and it supplies no support for
retaining this strategy as an improvement. Standard LNS's best endpoint was
**386.3955317683576**; sharing's best was **390.9708656556177**.

The sharing operator completed 1,223 calls, generated 3,206 feasible proposals,
and accepted nine moves: five primary and four secondary improvements. Its
direct primary gains summed to **8.823981**, using **20.0635 seconds** across
the ten 20-second searches. Thus sharing can improve individual incumbent
scores on the actual database, but that did not translate into better final
scores under the matched budgets. The favorable three-seed pilot alone would
have led to the wrong retention decision.

Mean measured search times were 20.0238 seconds for standard LNS and 20.0087
seconds for sharing; maxima were 20.1145 and 20.0834 seconds respectively.
Seed 10 overlapped the end of the test suite. Excluding that pair leaves means
**395.271218** and **401.474151** respectively, so the decision is unchanged.
These are short stochastic experiments on two initial fleets, not a proof that
every possible sharing neighborhood is unhelpful or that the saved fleet is optimal.

All **38 benchmark endpoints** passed ESA validation, and every preservation
audit passed. A separate fresh evaluator also checked all **five real benchmark
endpoints that retained shared intermediate nodes**. Both internal evaluators
agreed exactly with ESA on all four fitness components, each ship's variance,
and each arrival time. Seed 11's accepted move changed route 0 and repriced
unchanged ship 10, explicitly exercising interaction accounting on the real graph
(ship indices here are zero-based).

The experimental implementation passed **110 tests**, including enabling,
disabling, resume, bounded shared/repeated visits and two-worker export. After
removing its unproductive search code, the retained solver passed **106 tests**.
The retained tests continue to accept beneficial legal shared proposals, reject
harmful or infeasible proposals, and verify exact evaluation of repeated visits
and changes involving several ships. LNS also now rejects malformed/overlong
proposals without aborting the trial.

## Reproducing the retired experiment

The active solver intentionally does not accept `sharing` as an operator.
For a research replay, use an isolated checkout and restore the two files in
`experimental_source_text` and `tests/test_sharing.py` from
`experimental_test_source` in the results JSON. Other source hashes and package
versions are recorded there. The archived strategy was enabled with:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --search-mode lns --lns-operators local segment-5 segment-10 segment-20 sharing --max-runtime 60 --output results-sharing-replay
```

Omitting `sharing` disables it. An archived sharing checkpoint can also be
resumed with `--lns-operators local segment-5 segment-10 segment-20` to disable
the strategy explicitly. These paths were tested, including worker state.
Reproduce the constructor and held-out comparison in that isolated checkout:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --from-scratch --restarts 2 --attempts 28 --seed 42 --max-runtime 60 --output results-sharing-constructor
.venv/Scripts/python.exe benchmark_lns.py --initial-solution results-sharing-constructor/solution.npy --modes lns lns-sharing --seconds 20 --seeds 10 11 12 13 14 15 16 17 18 19 --output benchmark-sharing-study-repeat
```

Raw runs are available locally in `benchmark-sharing-pilot`,
`benchmark-sharing-broad-pilot`, `benchmark-sharing-constructor-pilot`, and
`benchmark-sharing-study`. The results JSON preserves the measured scores and
experimental source even if those ignored directories are later cleaned up.
