# Bottleneck-driven optimization and diagnostic analysis

Date: 2026-12-05. Input source revision: `0e6ac1e46e5042cd429997d8906c400e8f37181d`. Exact implementation hashes, environment, seed set and database/evaluator fingerprints are recorded in [benchmark metadata](benchmark-bottlenecks/metadata.json).

## Objective verification and implementation

The supplied ESA UDP sets `_fitness_scaling = 10000` at line 115 and computes `variances.max() * self._fitness_scaling` in `_compute_fitness` at line 553. Thus the official objective is **10,000 times the largest chronologically penalized ship variance**, subject to origin validity, directed-path validity and arrival spread at most the window. It is not the sum of fleet variances or the variance of the ships' expected arrivals. Tests execute the actual official evaluator to verify this relationship and tied-bottleneck behavior.

Previously, `WarmSearch.step` sorted ships by decreasing variance but selected `order[iteration % n_ships]`. This assigns approximately one twelfth of all trials to each ship, irrespective of how far below the maximum its cost is. Sorting the visit order did not prioritize the amount of search effort. The descending sorted-variance acceptance tie-break was already present; this change retains it and tests it explicitly.

New searches default to the `bottleneck` policy in `bottlenecks.py`. At each completed trial, the current fleet's expected arrivals and full penalized variances determine priorities. Nine out of ten trials select a ship with variance at least 95% of the current maximum. Within that active group, the least-served ship is selected first, with larger variance breaking equal service counts. This avoids starving another tied or near-tied maximum. Every tenth trial explores the fleet's least-served ship. The threshold and allocation are heuristics, not additional problem constraints.

Selected ships use the existing two-edge local polishing and randomized short-segment beam reconnection. Polishing runs on a ship's first selection and every 32nd subsequent selection. The legacy arm retains its original first-12-trial polishing schedule. Thus the warm comparison measures the new allocation policy **and its polishing cadence**, not a perfectly isolated change of ship selection alone. No new global routing, sharing model, or full-fleet reconstruction was added to warm search.

Each changed candidate is encoded and evaluated against the **entire fleet**. Single-ship arrival bounds come from the other ships: `[max(other arrivals)-window, min(other arrivals)+window]`. This proposal bound does not replace exact float32 fleet feasibility or chronological penalty evaluation. Before commitment, the best candidate must pass the official ESA evaluator and strictly improve `(official objective, descending sorted penalized ship variances)` lexicographically. For example, `(10,10,1) -> (10,9,1)` is a useful secondary improvement even though the maximum stays 10; it can enable a later reduction of the remaining 10. An increase in the primary objective is never exchanged for a secondary gain.

Validated incumbents, policy, selection and acceptance counts, objective-setting-ship counts, diagnostics and random state are committed together. An interrupted partial trial leaves the previous checkpoint state intact. Every accepted incumbent is checkpointed, and loaded and final solutions are officially validated. Existing output protection remains in force. Legacy checkpoints without policy metadata retain round-robin until `--ship-policy bottleneck` explicitly migrates them; fresh warm searches use bottleneck by default.

## Initial per-ship audit

The controlled warm experiments start from `results-warm-verified/solution.npy`, the existing feasible solution with objective **431.036939007754**. The original `results/solution.npy` has score **431.51475976628717**. Both existing result directories are preserved, with before/after SHA-256 verification. New experimental solutions are stored separately.

The following table uses the official evaluator's per-edge chronological multipliers and independently checks its per-ship variance totals and expected arrivals. Variance before penalties is the sum of base edge variances; variance after penalties is the total used in the objective. `Shared` excludes the common final destination. Every ship additionally shares that destination, which has no departing edge and contributes no direct variance penalty. `Repeated` counts distinct nodes visited more than once within a route, including any nonterminal destination visit. Top-ten percentages refer to the ten largest **penalized edge contributions**, or all edges when fewer than ten exist.

| Ship | Variance before penalties | Variance after penalties / total | Arrival | Jumps | Shared | Repeated | Top ten % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.043103693901 | 0.043103693901 | -0.507268488 | 286 | 0 | 0 | 11.816 |
| 2 | 0.026059925378 | 0.026059925378 | -0.508114994 | 172 | 0 | 0 | 17.810 |
| 3 | 0.009871050355 | 0.009871050355 | -0.508555293 | 70 | 0 | 0 | 41.471 |
| 4 | 0.001692032034 | 0.001692032034 | -0.418974698 | 2 | 0 | 0 | 100.000 |
| 5 | 0.001786263485 | 0.001786263485 | -0.286434591 | 2 | 0 | 0 | 100.000 |
| 6 | 0.001769942348 | 0.001769942348 | -0.098442242 | 2 | 0 | 0 | 100.000 |
| 7 | 0.001651878818 | 0.001651878818 | 0.110474728 | 1 | 0 | 0 | 100.000 |
| 8 | 0.001676387445 | 0.001676387445 | 0.226609066 | 2 | 0 | 0 | 100.000 |
| 9 | 0.001875746806 | 0.001875746806 | 0.479322821 | 3 | 0 | 0 | 100.000 |
| 10 | 0.015063767875 | 0.015063767875 | 0.490214020 | 89 | 0 | 0 | 32.146 |
| 11 | 0.030892854154 | 0.030892854154 | 0.491369158 | 202 | 0 | 0 | 16.143 |
| 12 | 0.042842993336 | 0.042842993336 | 0.491202772 | 298 | 0 | 0 | 11.108 |

All starting reuse penalties are zero. This rules out active reuse penalties as the explanation for this incumbent's plateau. It does not prove that the algorithm's conservative prohibition on new shared nodes is globally optimal. For the two highest-cost ships, the ten most expensive edges account for only about 11?12% of route variance: their costs are spread over hundreds of jumps. A single unusually expensive edge is not the main explanation. Detailed edge identities, base and penalized costs, means and multipliers are retained in [initial_ships.json](benchmark-bottlenecks/initial_ships.json) and each run's `ships.json`.

The variance bottlenecks and arrival-boundary ships differ. Initially ship 1 sets the objective, with ship 12 close behind. Ships 3 and 11 set the earliest/latest arrivals. Ship 1's lower permitted arrival is about -0.508630842, leaving only 0.001362354 below its present arrival. Ship 12's upper permitted arrival is about 0.491444707, leaving only 0.000241935 above its present arrival. Removing positive-progress edges from ship 1 or negative-progress edges from ship 12 readily violates these bounds. These small margins explain why cheaper geometric reconnections often fail synchronization.

## Benchmark protocol and interpretation

The benchmark uses seeds **0 through 9**, three arms per seed, and **20 seconds of wall-time search per arm**. The execution order rotates across seeds. The original constructor runs repeated restarts with 28 walks per ship until the budget ends, preserving its best completed feasible fleet. Both warm policies start independently from the same fixed NPY and do not inherit results from another seed. Each warm policy receives the same budget and uses the same existing route neighborhoods. This is the relevant controlled comparison for allocating warm-start effort.

Initial database/graph loading and the shared official NetworkX evaluator setup are excluded from all search timers and recorded in metadata. The original solver's per-run sparse graph indexing is included in its budget. Warm candidate official checks, checkpoint writes and diagnostic overhead count against its budget. Final validation and edge audits are outside the search timer. Small cooperative deadline overruns are reported. The saved initial warm solution has historical construction/optimization work outside this experiment; therefore a warm-versus-cold score difference is an **incremental-budget comparison**, not proof of superiority from a fresh unsolved instance with equal total lifetime computation.

Cold `generated/accepted/rejected` counts refer to **complete fleets** evaluated by the original solver, not individual partial walks. Warm counts refer to the returned route proposals evaluated in completed trials; unchanged polishing results count as generated and rejected, while no-proposal trials contribute zero candidates. `evaluated` counts changed complete-fleet candidates. Partial proposal work interrupted at the deadline does not commit diagnostics or random state. These candidate count units must not be equated across cold and warm search.

A feasible individual variance improvement without a strict global objective decrease can be accepted as a secondary improvement. Consequently that diagnostic count is not automatically a count of rejected candidates. Separate arrival-rejection and acceptance-plateau counts resolve the distinction.

Raw outputs: [runs.json](benchmark-bottlenecks/runs.json), `runs.csv`, per-run `diagnostics.json`, `report.json`, `ships.json`, and the two warm arms' complete checkpoints. [best.json](benchmark-bottlenecks/best.json) identifies the retained best feasible artifact, and `preservation.json` verifies existing result hashes. All published final vectors are checked against the supplied official ESA evaluator. The supplied artifact's hash, rather than an assumed remote service version, defines the official evaluator used here.

## Measured scores across ten seeds

All **30 final fleets were feasible and independently accepted by ESA**. Search times ranged from 20.000024 to 20.010819 seconds. Shared setup took 15.660 seconds.

| Mode | Feasible | Mean score | Median | Best | Worst | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 10/10 | 442.636780670 | 445.037299091 | 429.048790661 | 454.807060833 | 8.179599084 |
| round-robin | 10/10 | 430.867451440 | 431.036939008 | 429.614293280 | 431.036939008 | 0.443936317 |
| bottleneck | 10/10 | 429.755075553 | 429.478178303 | 428.262381301 | 430.765460005 | 0.821702532 |

| Seed | Original cold | Previous warm | Bottleneck warm | Bottleneck minus previous warm |
| --- | ---: | ---: | ---: | ---: |
| 0 | 429.048790661 | 431.036939008 | 428.986224179 | -2.050714829 |
| 1 | 446.070233679 | 431.036939008 | 430.429258413 | -0.607680595 |
| 2 | 444.211926833 | 431.036939008 | 429.478178303 | -1.558760705 |
| 3 | 434.436858864 | 431.036939008 | 429.478178303 | -1.558760705 |
| 4 | 433.440255511 | 431.036939008 | 430.429258413 | -0.607680595 |
| 5 | 454.807060833 | 431.036939008 | 429.478178303 | -1.558760705 |
| 6 | 445.862671349 | 431.036939008 | 429.478178303 | -1.558760705 |
| 7 | 440.848207763 | 430.900824031 | 430.765460005 | -0.135364025 |
| 8 | 451.392559489 | 429.614293280 | 430.765460005 | 1.151166725 |
| 9 | 446.249241718 | 430.900824031 | 428.262381301 | -2.638442729 |

Bottleneck warm won **9/10** paired seeds and lost **1/10**. Its mean improvement was **1.112375887 score units (0.2582%)** over the previous warm scheduler. A two-sided exact paired sign test, excluding ties, gives **p = 0.021484375**. This is evidence under the tested instance and short budget, not a guarantee across longer budgets or other databases. Seed 8 is a concrete counterexample to universal dominance. Wall-time stopping also means repeated runs of one seed need not stop at exactly the same trial; fixed-trial deterministic resumption is tested separately.

Seed choice materially affects cold initialization: its observed range exceeds 25 score units, compared with approximately 1.42 for the previous warm search and 2.50 for bottleneck warm. Warm search reduces exposure to poor initial constructions, but its attainable score still depends on sampled reconnects. The paired sign test compares algorithms, not a formal causal test of seed identity; there is only one timed run per seed and mode.

## Candidate outcomes and allocation

The following totals cover the ten runs of each warm policy. Units are returned proposals in completed trials, as defined above.

| Measure | Previous warm | Bottleneck warm |
| --- | ---: | ---: |
| Completed trials | 77,894 | 65,647 |
| Generated proposals | 2,592 | 6,232 |
| Changed candidates evaluated | 2,472 | 4,123 |
| Accepted candidates | 50 | 33 |
| Rejected candidates | 2,542 | 6,199 |
| Unchanged proposals | 120 | 2,109 |
| Rejected by arrival window | 2,422 | 4,090 |
| Rejected by origin/path constraints | 0 | 0 |
| Remaining rejected/unselected candidates | 0 | 0 |
| Accepted strict objective improvements | 3 | 16 |
| Accepted secondary improvements | 47 | 17 |
| Feasible individual improvements without strict global gain | 47 | 17 |
| Individual improvements rejected by arrival window | 2,422 | 4,090 |

For round-robin, **97.977% of changed candidates were rejected by arrival constraints**. All feasible individual improvements without a global decrease were accepted as secondary improvements in this experiment; they were not rejected merely because the maximum stayed unchanged.

For bottleneck, **99.200% of changed candidates were rejected by arrival constraints**. All feasible individual improvements without a global decrease were accepted as secondary improvements in this experiment; they were not rejected merely because the maximum stayed unchanged.

The original solver generated ten complete fleets, one per seed; all ten were accepted as their runs' first incumbents. Its remaining time included incomplete construction work at the deadline. Partial walks are not reported as generated complete solutions.

| Ship | Previous warm selections | Bottleneck warm selections | Previous objective-setting observations | New objective-setting observations |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6,497 | 29,545 | 77,894 | 61,756 |
| 2 | 6,492 | 659 | 0 | 0 |
| 3 | 6,492 | 656 | 0 | 0 |
| 4 | 6,488 | 654 | 0 | 0 |
| 5 | 6,490 | 655 | 0 | 0 |
| 6 | 6,489 | 655 | 0 | 0 |
| 7 | 6,487 | 652 | 0 | 0 |
| 8 | 6,487 | 654 | 0 | 0 |
| 9 | 6,492 | 655 | 0 | 0 |
| 10 | 6,492 | 659 | 0 | 0 |
| 11 | 6,493 | 661 | 0 | 0 |
| 12 | 6,495 | 29,542 | 0 | 3,891 |

Ships 1 and 12 received **16.679%** of previous warm trials and **90.007%** of bottleneck trials. Ship 1 set the objective throughout all previous warm runs. In the new runs it set the maximum in 61,756 completed-trial observations and ship 12 in 3,891. Nine new final fleets were limited by ship 1, but the best final fleet was limited by ship 12. The identity of the bottleneck is therefore not invariant, and re-evaluation is necessary.

## Runtime bottlenecks

Mean measured stage times per 20-second run follow. Categories are disjoint within an arm; residual time includes scheduler bookkeeping, progress/deadline checks, checkpoint IO and other overhead.

| Stage | Cold seconds | Previous warm seconds | Bottleneck warm seconds |
| --- | ---: | ---: | ---: |
| graph_index | 1.263239 | 0.000000 | 0.000000 |
| suffixes | 15.369162 | 0.000000 | 0.000000 |
| construction | 3.225880 | 0.000000 | 0.000000 |
| local_polish | 0.128482 | 0.050598 | 2.509894 |
| reconnections | 0.000000 | 16.986767 | 13.721985 |
| fleet_evaluation | 0.006942 | 0.000000 | 0.000000 |
| candidate_evaluation | 0.000000 | 1.600940 | 2.648612 |
| official_candidate_validation | 0.000000 | 0.074288 | 0.054391 |

Initial construction is dominated by suffix-tree rebuilding: approximately 76.8% of its budget, compared with 16.1% in walk construction and 0.64% in local polishing. In warm search, reconnect generation dominates, taking about 84.9% of the previous budget and 68.6% of the new budget. The new policy also spends about 12.5% polishing heavily selected long routes and 13.2% evaluating full-fleet candidates. Candidate official validation is below 0.4% of either warm budget; skipping ESA checks would not solve the performance problem.

There are two different bottlenecks. **Runtime:** repeated global suffix searches dominate fresh construction, while beam generation dominates warm search. **Score:** the warm neighborhood produces overwhelmingly arrival-infeasible cheaper routes and has too little coordination across ships. Prioritization fixes wasted allocation and improves the measured score, but does not remove that synchronization barrier.

## Best retained feasible solution

The new best objective is **428.2623813014652**, a **0.6437%** reduction from the common warm initial score. It is retained at `benchmark-bottlenecks\seed-09\bottleneck/solution.npy`. Its full fitness vector is `[428.2623813014652, 0.0, 0.0, -7.557868957519531e-05]`. Existing `results/` and `results-warm-verified/` artifacts retain their original hashes.

| Ship | Before penalties | After penalties / total | Arrival | Jumps | Shared except destination | Repeated | Top ten % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.042515685185 | 0.042515685185 | -0.508112311 | 288 | 0 | 0 | 11.731 |
| 2 | 0.026059925378 | 0.026059925378 | -0.508114994 | 172 | 0 | 0 | 17.810 |
| 3 | 0.009871050355 | 0.009871050355 | -0.508555293 | 70 | 0 | 0 | 41.471 |
| 4 | 0.001692032034 | 0.001692032034 | -0.418974698 | 2 | 0 | 0 | 100.000 |
| 5 | 0.001786263485 | 0.001786263485 | -0.286434591 | 2 | 0 | 0 | 100.000 |
| 6 | 0.001769942348 | 0.001769942348 | -0.098442242 | 2 | 0 | 0 | 100.000 |
| 7 | 0.001651878818 | 0.001651878818 | 0.110474728 | 1 | 0 | 0 | 100.000 |
| 8 | 0.001676387445 | 0.001676387445 | 0.226609066 | 2 | 0 | 0 | 100.000 |
| 9 | 0.001875746806 | 0.001875746806 | 0.479322821 | 3 | 0 | 0 | 100.000 |
| 10 | 0.015063767875 | 0.015063767875 | 0.490214020 | 89 | 0 | 0 | 32.146 |
| 11 | 0.030892854154 | 0.030892854154 | 0.491369158 | 202 | 0 | 0 | 16.143 |
| 12 | 0.042826238130 | 0.042826238130 | 0.491032720 | 299 | 0 | 0 | 11.113 |

Ship 1's route became **longer** (286 to 288 jumps) while its variance decreased. Ship 12 uses 299 jumps, well below 500, and now determines the maximum. This illustrates why minimizing jumps is not equivalent to minimizing variance. All reuse penalties remain zero. The common arrival spread is approximately 0.999924421; the timing constraint still has little slack.

## Five next improvements, ranked by the observed evidence

| Rank | Improvement | Why the measured bottleneck supports it | Expected potential | Complexity / computational cost |
| ---: | --- | --- | --- | --- |
| 1 | Arrival-aware reconnect generation with multiple temporal labels and bounded temporal reachability | 98?99% of changed candidates fail the arrival window. Filter hopeless partial paths and retain alternatives spanning feasible mean offsets before completing and evaluating a route. Preserve signed offsets and use exact float32 validation at acceptance. | High relative to generating more of the same infeasible candidates | Medium to high / medium with capped labels |
| 2 | Joint moves involving variance bottlenecks and arrival-boundary ships, with adaptive rendezvous intervals | Ships 3 and 11 constrain ships 1 and 12 even though they do not set the objective. A noncritical ship may have enough variance slack to buy a better time position. Coordinate the entire move so the fleet objective improves; preserve a separate best incumbent if exploratory working states are allowed. | High but not demonstrated by this experiment | High / medium to high |
| 3 | Larger, time-balanced segment exchanges and origin alternatives | The worst ships' costs span hundreds of edges, and their top ten edges contribute only about 11?12%. Current reconnects remove at most six edges and add at most seven. Paired segment changes can compensate timing deltas that would be infeasible separately; more hops can lower variance. | Medium to high | Medium to high / controllable by beam and segment caps |
| 4 | Persistent diverse route pools and occasional competitive reconstruction | Cold seed scores vary widely, with seed 0 better than the old warm baseline. Retain alternatives by arrival, origin and node usage, then attempt full-fleet combinations or restarts without discarding the incumbent. The loss on seed 8 also cautions against eliminating exploration. | Medium, especially for escaping a local route basin | Medium / medium |
| 5 | Accelerate suffix trees and reconnect scans while retaining numerical semantics | Suffixes consume about 77% of cold time; reconnect generation consumes most warm time. Faster sparse/compiled loops permit more useful trials in the same budget. Reuse a graph index, but do not blindly reuse blocked-node suffix trees after reservations change. | Indirect score benefit through more search per second | Medium / lower runtime after preprocessing |

These are proposed next steps, not additional algorithms implemented in this change. Unrestricted sharing is not ranked first because the measured plateau has zero active reuse penalties and overwhelming arrival rejection. Sharing remains a legal and potentially useful future experiment, with complete chronological rescoring required.

## Tests and reproduction

**48 automated tests passed**, including the original solver and warm-start tests plus new cases for near ties, allocation fairness, explicit official minimax scoring, secondary tie-breaking, a cheaper individual route that worsens another ship through reuse penalties, arrival rejection counts, atomic scheduler/RNG rollback, deterministic resume, legacy-policy migration, CLI policy overrides, official edge audits, and the paired-test calculation. All thirty benchmark endpoint vectors were independently verified by ESA; the retained best was also rechecked through `validate_official.py` after benchmarking.

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe benchmark_bottlenecks.py --seconds 20 --seeds 0 1 2 3 4 5 6 7 8 9 --output benchmark-bottlenecks-new
.venv/Scripts/python.exe validate_official.py benchmark-bottlenecks/seed-09/bottleneck/solution.npy
```

Continue the retained best into a fresh output directory, preserving the experiment artifacts:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume benchmark-bottlenecks/seed-09/bottleneck/checkpoint.json --max-runtime 600 --output results-bottleneck-next
```

The saved policy is already `bottleneck`. A fresh initial NPY also defaults to that policy. Use `--ship-policy round-robin` for the previous allocation behavior, or `--ship-policy bottleneck` to migrate an older checkpoint without changing its saved routes or resetting its random state. Changing policy deliberately changes subsequent proposal order; resuming without an override retains the saved policy and counters.
