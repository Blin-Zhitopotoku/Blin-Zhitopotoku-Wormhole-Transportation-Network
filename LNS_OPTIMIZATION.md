# Adaptive Large Neighborhood Search

Date: 2026-12-05. Input repository revision: `148fb23c4efc8504b5d68cbed5c5e57db58e0591`. Existing result files are preserved. The pre-existing user edit to `.gitignore` was left intact.

## Implemented behavior

LNS extends the bottleneck-driven warm optimizer through `--search-mode lns`; `--search-mode local` retains the previous implementation and remains the compatibility default. Search mode and enabled operators are persisted in checkpoints. Loading or resuming a feasible solution never discards that incumbent, and all accepted moves must improve `(official objective, descending sorted penalized ship variances)` lexicographically. The primary objective is unchanged: `10000 * max(ship variances)`.

The operators implemented in `lns.py` are:

| Operator | Destroy | Repair |
| --- | --- | --- |
| `local` | Previous short local neighborhood | Existing local polishing and small random reconnects |
| `segment-3` | 3 consecutive edges | Bounded resource-constrained reconstruction |
| `segment-5` | 5 consecutive edges | Same, with a larger hop/time neighborhood |
| `segment-10` | 10 consecutive edges | Bidirectional reconstruction across a medium segment |
| `segment-20` | 20 consecutive edges | Bidirectional reconstruction across a large segment |
| `whole-route` | A ship's entire route | New allowed-origin selection and randomized temporal routing to the destination |
| `multi-ship` | Two complete ship routes | Joint repair of the selected bottleneck and either another high-variance ship or an arrival-boundary ship |

A segment draws a replacement length from approximately `destroyed length - 1` through `destroyed length + 2`, capped by the remaining full-route jump allowance. Every consecutive pair is a real directed edge. Retained route prefixes/suffixes and other ships' reserved nodes constrain candidate labels. A replacement is simple within the repaired segment and cannot introduce a new intersection with retained nodes. The common terminal destination remains shareable. These conservative simplicity/disjointness choices are algorithm restrictions, not official problem constraints.

Whole-route repair cycles shuffled allowed origins, constructs randomized temporal compensation paths and finishes with a variance-weighted suffix. Multi-ship repair removes both routes from the reservation mask, samples a common arrival interval compatible with every untouched ship, repairs the selected pair in randomized order, and reserves the first repaired route before constructing the second. Both routes are proposed together; failure of either never commits half a move. The partner is sampled between another high-variance ship and the ship constraining the selected ship's useful arrival direction.

## Investigation of constrained path reconstruction

The adaptive multi-operator design is motivated by Ropke and Pisinger's framework, which varies the use of competing neighborhoods according to their historical performance. The scoring and incumbent policy here are specific to this solver rather than a reproduction of their pickup-and-delivery algorithm. [Ropke and Pisinger, Transportation Science, 2006](https://pubsonline.informs.org/doi/abs/10.1287/trsc.1050.0135).

Resource-constrained pathfinding research supports retaining labels with cost and resource information and combining partial paths; negative resources require particular care. The Wormhole mean is signed, its final resource is an interval, and repeated temporal cycles are possible in the underlying graph. These facts prevent blindly applying an earlier-time dominance rule or nonnegative-time shortest-path assumptions. This implementation uses bounded, simple labels and makes no exact RCSP optimality claim. [Ahmadi, Raith and Jalili, ESA 2025](https://drops.dagstuhl.de/storage/00lipics/lipics-vol351-esa2025/html/LIPIcs.ESA.2025.97/LIPIcs.ESA.2025.97.html).

The investigated choices and decisions were:

| Method | Assessment for this problem | Use |
| --- | --- | --- |
| Ordinary Dijkstra on variance | Valid because variance weights are positive, but ignores required temporal correction | Whole-route proposal suffixes |
| Dijkstra on temporal means, or arbitrary variance-plus-mean weights | Signed means can produce negative weights/cycles; standard Dijkstra is unsafe | Not used |
| Dense hop/time dynamic programming or unrestricted exact labeling | Can represent resource tradeoffs but is too large without strong sparsification at this graph size | Not implemented as a global exact solver |
| Bounded bidirectional resource labels | Allows both mean signs, varied path lengths and short-budget partial-path matching | Segment repairs |

Each label stores its endpoint, directed node sequence, mean sum and variance. Forward labels use outgoing edges. Backward labels use incoming edges, retaining the **original edge mean sign**, not negating it. Both fronts retain the incumbent corridor as an extra label, enabling an alternative half-path to reconnect to it. Fronts are joined by a checked directed edge and must have disjoint node sets.

The beam is capped at 48 ranked labels plus the corridor label per depth. Ranking combines variance with deviation from the desired temporal interval; it is heuristic, not a valid dominance proof. Optimistic remaining-hop bounds use the graph's minimum and maximum edge means, so temporary progress in either time direction is permitted. Positive variance permits pruning a partial segment that already costs more than the segment being replaced. The tested 20-edge synthetic case replaces every edge and cannot be repaired by the old two-edge neighborhood, establishing that the implementation truly supports larger changes.

The permitted segment-mean interval derives from the other ships' official arrival constraints and the current route's arrival. A small proposal-only tolerance covers typical float32 summation differences. Every completed proposal is checked again using the full route's float32 arrival recurrence, then the entire fleet is evaluated with chronological reuse penalties. This filtering can miss good routes, but cannot make an invalid candidate an incumbent.

Whole-route suffix trees are cached by the exact frozen set of reserved nodes, with a four-entry cache. Arrival interval changes do not invalidate a variance-only tree, but reservation changes do: the cache key reflects that distinction. The cache is transient and discarded on resume; it influences runtime, not the saved random trajectory or adaptive choices.

## Adaptation, measurements and interruption

Every enabled eligible operator is tried before weighted sampling begins. Subsequent weights are `(0.2 + accumulated_reward / max(1, calls)) / nominal_work_cost`. Accepted primary improvements earn 9, secondary improvements earn 2, and relative objective gain adds further reward. Failed repairs receive no success reward. Work priors penalize expensive whole-route and multi-ship attempts. These deterministic priors and success totals drive selection; measured elapsed seconds do not, so fixed-trial continuation can be reproduced after resumption.

Per-operator statistics include completed calls, generated/evaluated/feasible full-fleet proposals, accepted primary/secondary moves, objective gain, failed repairs, arrival/path rejections, timeouts, seconds and accepted changed-edge counts. `destroyed_edges` describes the attempted neighborhood scope, and `ships_repaired` describes the scope of completed attempts rather than the number of accepted ship changes. Generated proposals may include duplicates; only one can become the incumbent in a trial. If an enabled segment does not fit a selected short route, local repair is the fallback.

Accepted incumbents are validated by the supplied ESA evaluator and checkpointed immediately. On a partial-trial interruption, route, RNG and adaptive decision counters roll back. Only timeout/runtime telemetry is retained. This telemetry does not affect subsequent operator selection. Checkpoints therefore resume the same adaptive choices, while accurately recording aborted work. The complete-fleet objective always outranks a single ship's cost improvement.

## All-operator pilot and retention decision

Pilot seeds were **0, 1 and 2**, each with 30 seconds, starting from the same existing score **428.2623813014652**. The best pilot score was **415.9366340127235**. All pilot endpoints were officially accepted. Pilot source text, hashes, environment, per-run checkpoints and timings are archived in [benchmark-lns-pilot](benchmark-lns-pilot/metadata.json).

| Operator | Completed calls | Feasible proposals | Accepted | Primary | Secondary | Total objective gain | Seconds incl. aborted work | Mean removed edges per accepted move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local | 319 | 1 | 1 | 0 | 1 | 0.000000 | 1.179 | 5.00 |
| segment-3 | 280 | 0 | 0 | 0 | 0 | 0.000000 | 0.617 | 0.00 |
| segment-5 | 206 | 4 | 3 | 1 | 2 | 0.257031 | 2.053 | 4.67 |
| segment-10 | 305 | 55 | 23 | 11 | 12 | 13.189627 | 19.150 | 8.57 |
| segment-20 | 101 | 39 | 15 | 4 | 11 | 9.655209 | 35.998 | 16.60 |
| whole-route | 9 | 8 | 0 | 0 | 0 | 0.000000 | 10.693 | 0.00 |
| multi-ship | 7 | 7 | 0 | 0 | 0 | 0.000000 | 16.338 | 0.00 |

The default retained pool is **local, segment-5, segment-10 and segment-20**. Medium and large repairs generated the large majority of accepted improvements. Segment-10 accepted changes removed an average of about 8.6 old edges, and segment-20 about 16.6: these are materially larger moves than the previous small reconnects. Local repair and segment-5 each had verified useful results at low cost and remain available for smaller opportunities.

Segment-3 generated no candidate in 280 completed attempts under the bounded beam. This is not a proof that all three-edge neighborhoods are exhausted. Whole-route and multi-ship repair generated feasible alternatives, but none improved the incumbent in this pilot and together consumed about 27 seconds of the 90-second budget. They remain implemented, selectable and tested, but are excluded from the retained default pool. The selection decision uses only the pilot; the comparison below uses separate, previously unused seeds.

The pilot's complete source is archived because the default operator list was chosen after the pilot. The explicit `lns-all` arm always enables every implemented operator regardless of that default. The exact source and configuration for the final comparison are archived separately with its metadata.

## Independent evaluation: ten new seeds

The retained operator set was fixed after the pilot. Evaluation used **seeds 10?19**, not pilot seeds 0?2, with **30 seconds allocated to each arm**. Both the previous bottleneck optimizer and retained-pool LNS started from the same fixed 428.2623813014652 solution. Pilot improvements were retained but were not fed into this controlled comparison. Arm order rotates across seeds.

Initial database/graph/evaluator setup and final validation are outside the search timer. Proposal generation, full-fleet candidate evaluation, candidate ESA checks and checkpoint writes count against the budget. Candidate loops use cooperative polling; reported elapsed times include short overruns while an in-progress operation finishes or aborts. Exact per-run timings are retained rather than described as identical physical stop times.

All **20 evaluation endpoints** and all **3 pilot endpoints** passed the official ESA evaluator. The final best was independently rechecked in a fresh evaluator instance and exported to `results-lns-best/`, including NPY, submission JSON, report, adaptive checkpoint and a verification record. Existing result files remain unchanged.

| Arm | Mean objective | Median | Best | Worst | Sample SD | Mean seconds | Maximum seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| previous | 426.319379649 | 426.205682525 | 425.156851852 | 428.262381301 | 1.050652837 | 30.000998 | 30.004180 |
| lns | 407.726685365 | 408.877821305 | 393.863348363 | 419.839043639 | 9.422636459 | 30.073494 | 30.281649 |

| Seed | Previous bottleneck | LNS | LNS minus previous |
| --- | ---: | ---: | ---: |
| 10 | 425.156851852 | 408.592613703 | -16.564238149 |
| 11 | 427.516923537 | 401.070361913 | -26.446561624 |
| 12 | 425.975761482 | 399.651192092 | -26.324569390 |
| 13 | 426.778404781 | 409.163028908 | -17.615375873 |
| 14 | 426.778404781 | 418.743577629 | -8.034827151 |
| 15 | 426.435603567 | 419.839043639 | -6.596559929 |
| 16 | 428.262381301 | 393.863348363 | -34.399032938 |
| 17 | 425.975761482 | 413.094358300 | -12.881403181 |
| 18 | 425.156851852 | 396.744697728 | -28.412154124 |
| 19 | 425.156851852 | 416.504631376 | -8.652220477 |

LNS won **10/10** pairs, with no ties or losses. Its mean score was lower by **18.592694284 (4.361%)**. The two-sided exact paired sign test gives **p = 0.001953125**. The best score, **393.8633483630838**, is **8.032%** below the common initial solution. These results are specific to this instance, initial solution and short budget; they are not a global optimality guarantee. LNS has larger seed-to-seed variation than the previous search, so evaluating multiple seeds remains useful.

### File-lock recovery and measurement provenance

The first evaluation batch completed seeds 10?16 and the full 30-second seed-17 LNS search. A Windows access error then interrupted its final NPY export refresh. Its authoritative checkpoint already contained the completed timer, adaptive counters and officially validated incumbent. That checkpoint was independently revalidated and exported to the fresh `benchmark-lns-recovered/` directory. Seed 17's search was **not rerun**, and no best-of-retries selection was performed. Its detailed intermediate timeline was unavailable and is explicitly marked incomplete in the recovered row.

Only the five previously unexecuted arms were subsequently run: seed 17 previous mode and both modes for seeds 18?19. A bounded retry was added for transient Windows access/sharing/lock errors during atomic replacement. It does not truncate the previous target and still raises for permanent failure. No repair, selection, acceptance, neighborhood or retention algorithm changed between evaluation batches. Exact source snapshots for each batch are archived, including the persistence-helper revision. The combined data and provenance are in [benchmark-lns-study](benchmark-lns-study/metadata.json); original per-batch data remains intact.

The longest elapsed LNS run was about 30.282 seconds, a 0.94% cooperative overrun. The allocated budgets were equal; this short difference should be considered when interpreting precise timing or throughput comparisons. Wall-time termination is not bit-for-bit reproducible under different machine loads; fixed-trial continuation is tested separately.

## Effectiveness of the retained operators

Totals below cover all ten evaluation runs. Gain is the immediate decrease of the global objective when that operator's candidate became incumbent. Secondary improvements can enable later gains, so zero immediate primary gain does not imply zero causal value. Changed edges count old edges absent from the accepted replacement; reconstructed candidates may retain part of the old corridor.

| Operator | Calls | Evaluated | Feasible | Accepted | Primary | Secondary | Global gain | Seconds | Mean changed edges / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local | 1096 | 58 | 1 | 1 | 0 | 1 | 0.000000 | 4.238 | 2.00 |
| segment-5 | 727 | 15 | 15 | 8 | 6 | 2 | 9.542958 | 8.127 | 4.62 |
| segment-10 | 583 | 169 | 169 | 50 | 24 | 26 | 36.902658 | 41.000 | 7.62 |
| segment-20 | 653 | 299 | 299 | 109 | 55 | 54 | 158.911343 | 231.678 | 16.12 |

| Full-fleet candidate measure | Previous | LNS |
| --- | ---: | ---: |
| Completed trials | 99632 | 3059 |
| Generated proposals | 9125 | 580 |
| Changed candidates evaluated | 5937 | 541 |
| Accepted candidates | 27 | 168 |
| Rejected candidates | 9098 | 412 |
| Arrival-window rejections | 5910 | 57 |
| Origin/path rejections | 0 | 0 |
| Accepted primary improvements | 20 | 85 |
| Accepted secondary improvements | 7 | 83 |

Arrival rejection among changed full-fleet candidates fell from **99.545%** to **10.536%**. Every segment-5, segment-10 and segment-20 candidate that reached complete-fleet evaluation in the retained-pool study was feasible; all 57 LNS arrival rejections came from the legacy local fallback. The constrained repair does substantial filtering before this count, so this is not the fraction of all partial labels that were feasible.

LNS generates fewer complete proposals and completes far fewer trials, but produces more useful candidates. Most of the primary score gain comes from 20-edge repair, with additional contribution from 10- and 5-edge neighborhoods. Its larger moves address the previous search's timing-infeasible small reconnects. The medium/large neighborhood should not be assessed by raw trial throughput alone.

Operator weights adapt from accepted outcomes, but their work priors are approximate. In these runs 20-edge repairs dominate elapsed time; further profiling of deterministic expansion/work counts could improve cost-aware allocation. No additional tuning was performed using the evaluation seeds.

## Validation, safety and remaining limits

The final suite passed **69 tests**. New coverage includes full 3/5/10/20-edge replacements, signed backward labels on a directed graph, alternative origins, whole-route reconstruction, joint repair of tied bottlenecks, failed pair rollback, official rejection of an arrival-infeasible fleet, graph/jump constraints, correct reservation-cache invalidation, adaptive rewards, checkpoint/RNG restoration, mode/operator CLI migration, malformed statistics and bounded Windows atomic-export retries. Original solver and warm-start tests continue to pass.

Every accepted candidate is evaluated against all ships and checked by the unchanged supplied ESA evaluator. A candidate improving only a single ship can still be rejected if fleet penalties, synchronization or the minimax ranking worsen. Trial failures retain the previous feasible incumbent. The final exported best was separately revalidated; its full objective vector is recorded in `results-lns-best/verification.json`.

The repair remains heuristic. Bounded beams, near-incumbent replacement lengths, raw-variance segment caps, simple labels and reserved-node exclusions can exclude useful alternatives. Whole-route reconstruction retains the previous randomized progress heuristic; it is not an exact signed-resource optimizer. Multi-ship reconstruction currently repairs a pair sequentially inside a shared sampled interval, rather than solving all routes jointly. Their lack of pilot gain is an empirical default-selection decision, not a proof of uselessness on other data or longer budgets.

All original inputs and earlier best artifacts retain their hashes, including prior bottleneck benchmark solutions and the pilot's better incumbents. New measurements, recovered copies and the final best use fresh directories. Per-batch preservation manifests are linked from `benchmark-lns-study/preservation.json`.

## Use and reproduce

Continue the new best without overwriting it:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results-lns-best/checkpoint.json --max-runtime 600 --output results-lns-next
```

Start LNS on another feasible NPY:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution path/to/solution.npy --search-mode lns --ship-policy bottleneck --max-runtime 600 --output results-lns-new
```

Run the default retained operator pool or explicitly enable every implemented operator:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution path/to/solution.npy --search-mode lns --lns-operators local segment-3 segment-5 segment-10 segment-20 whole-route multi-ship --max-runtime 600 --output results-lns-all
```

Reproduce the pilot and independent comparison in fresh directories:

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe benchmark_lns.py --modes lns-all --seconds 30 --seeds 0 1 2 --output benchmark-lns-pilot-new
.venv/Scripts/python.exe benchmark_lns.py --modes previous lns --seconds 30 --seeds 10 11 12 13 14 15 16 17 18 19 --output benchmark-lns-new
.venv/Scripts/python.exe validate_official.py results-lns-best/solution.npy
```

Metadata archives exact code and environment. The original all-operator pilot precedes the default retention decision; `lns-all` always explicitly enables the entire implemented pool. The final evaluation uses the fixed retained pool. Re-running the current benchmark needs no recovery steps unless an actual interruption occurs; ordinary optimizer checkpoints remain resumable independently of the benchmark driver.
