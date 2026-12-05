# Wormhole Transportation Network solver

An executable heuristic solver for [ESA's SpOC 2 challenge](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About), using the database and original evaluation code included in this repository.

The solver finds routes for all 12 ships, synchronizes their expected arrivals within the database's time window, and minimizes the largest ship variance found during the search. It validates every candidate fleet before accepting it. This is a stochastic optimization method, with no guarantee of global optimality or feasibility on arbitrary replacement databases.

## Install and run

With Python 3.11 or newer, install the official evaluator dependencies and run:

```powershell
python -m pip install -r requirements-validation.txt
python wormhole_solver.py --max-runtime 600
```

If you use [uv](https://docs.astral.sh/uv/) on Windows:

```powershell
uv venv --python 3.13
uv pip install --python .venv/Scripts/python.exe -r requirements-validation.txt
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe wormhole_solver.py --max-runtime 600
```

On Linux/macOS, use `.venv/bin/python` in place of `.venv/Scripts/python.exe`.
The database and default `results/solution.npy` are resolved relative to the solver.
By default, the solver loads that solution and runs the existing local warm optimizer
for 60 seconds. Use `--search-mode lns` to select LNS, or `--resume results/checkpoint.json`
to continue the saved random stream and adaptive search history.

`results/` is the only permanent results directory. Its saved solution was independently
revalidated with the supplied official ESA evaluator on 2026-12-05:

| Check | Result |
| --- | --- |
| Objective (lower is better) | 318.7062928282103 |
| Invalid origins / paths | 0 / 0 |
| Arrival spread | 0.9999210834503174 (limit: 1) |
| Maximum jumps per ship | 351 (limit: 500) |

| File | Contents |
| --- | --- |
| `solution.npy` | The 6,000-integer decision vector |
| `submission.json` | The challenge's JSON submission format |
| `report.json` | Fitness, constraints, routes and winning run metadata |
| `checkpoint.json` | Winning routes, random stream and adaptive search state |
| `verification.json` | Official validation and solution/database/evaluator hashes |

A directory named `results` is initialized only with an officially validated feasible
solution. Once a solution exists, all four solver artifacts are replaced only for a
**strictly lower official objective**. Equal-score moves, periodic checkpoints,
zero-budget runs and worse inputs leave the saved artifacts unchanged. Secondary
improvements remain available to the search in memory. `verification.json` is updated with the saved solution's official fitness and hashes.
Resume also repairs incomplete exports from a previously committed improvement.

For temporary experiments, choose a fresh ignored directory with `--output results-experiment`.
Experimental directories retain periodic checkpoints and secondary improvements.
The original multistart constructor remains available explicitly:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --from-scratch --restarts 30 --attempts 168 --seed 123 --output results-experiment
```

From-scratch mode requires a fresh experimental output directory. It still uses only
the standard library. Nothing is submitted to ESA automatically.

## Continue optimizing an existing solution

Install the validation dependencies, then load the existing feasible chromosome:

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-validation.txt
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --max-runtime 600 --checkpoint-interval 30
```

Warm-start reconstructs the loaded routes and retains their fleet as its incumbent. It first tries local route improvements within the arrival interval permitted by the other ships, then proposes randomized short segment reconnections with a bounded beam. New warm searches prioritize the ships within 5% of the largest current variance, share work fairly among those near bottlenecks, and spend every tenth trial exploring an underserved ship. They check the complete fleet before accepting a move. It does not invoke the original from-scratch constructor. On minimax plateaus it can improve secondary ship costs while keeping the primary objective unchanged.

The loaded solution, every exported incumbent, and the final solution are checked with the supplied official ESA evaluator. Single-worker search also checks each accepted move immediately. Independent workers use the exact fleet evaluator locally; the coordinator checks each received incumbent with ESA before checkpointing it, including incumbents from workers that do not win. An invalid or malformed input fails before creating a checkpoint or exporting a solution. Every exported incumbent is feasible and has an official objective no greater than the solution loaded for that invocation. External input files and aliases of permanent result files remain protected. Loading `results/solution.npy` into `results/` is supported; only a strictly better official objective is saved there.

`--max-runtime` is the **optimization budget in seconds**; warm-start defaults to 60 seconds. Database loading, graph construction, initial ESA validation and final ESA validation/export are additional work. The official NetworkX graph is loaded once per invocation and can take substantial time and memory on this two-million-edge instance. Search uses cooperative deadline checks and may finish a short validation or filesystem operation after its deadline. A budget of zero validates the loaded solution without editing routes; an existing equal or better permanent result stays unchanged. The original multistart mode also accepts the limit and returns its best complete feasible fleet; if none has been found, it exits without a solution. `--restarts` and `--attempts` configure the original multistart mode only.

## Adaptive arrival-time windows

Enable joint window and route optimization with either local warm search or LNS:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --arrival-strategy adaptive --max-runtime 600
.venv/Scripts/python.exe wormhole_solver.py --arrival-strategy adaptive --search-mode lns --max-runtime 600
```

The challenge's window width stays fixed. The new search explores its centre,
starting with coarse offsets, refining near promising centres, and reducing work
on unsuccessful windows. It reuses a bounded archive of route alternatives,
including routes from rejected proposals. Boundary ships and a bottleneck can
change together; one ship may become more expensive if the complete fleet improves.
The exact fleet evaluator and official ESA validator still decide acceptance.

Window work targets 12% of search time after one initial probe, with a cooperative
0.15-second repair limit per probe. At most four ships change in a window trial.
These limits and failure cooldowns control cost; they do not prove other windows
are infeasible. The previous implementation remains available with
`--arrival-strategy off`, the default for a new run. Resume retains its saved setting;
pass `--arrival-strategy adaptive` to migrate an older checkpoint.

`--arrival-centre C --arrival-strategy adaptive` targets one fixed centre for
diagnosis. It constrains proposals, not the fallback incumbent: if no improvement
is found there, the original feasible solution remains. Reports record per-window
scores, visits, repairs, reuse, skips and time; checkpoints also retain the route
archive and sampler state. See [ARRIVAL_OPTIMIZATION.md](ARRIVAL_OPTIMIZATION.md)
for the analysis, equal-budget benchmark and limits of the window comparison.
Across five 30-second seeds, adaptive local search won 3/5 comparisons and adaptive
LNS won 2/5, with the remaining runs tied. The best officially validated score was
**318.7062928282103**, now in `results/`.

## Adaptive Large Neighborhood Search (LNS)

Enable LNS on an existing feasible solution:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --search-mode lns --max-runtime 600 --output results-lns
```

`--search-mode local` retains the previous bottleneck-driven optimizer and remains the compatibility default. Resume restores the saved search mode; add `--search-mode lns` to migrate an older local checkpoint. The incumbent, origin/path validity, 500-jump limit, synchronized arrivals, complete chronological penalties and official minimax objective are checked before committing an improvement. LNS preserves the existing sorted-variance secondary criterion and never exports a result worse than its loaded feasible incumbent.

LNS supports these destroy-and-repair operators:

| Name | Reconstruction |
| --- | --- |
| `local` | Previous local polishing and small random reconnects |
| `segment-3` | Destroy approximately 3 edges, replace with a constrained path |
| `segment-5` | Destroy approximately 5 edges |
| `segment-10` | Destroy approximately 10 edges |
| `segment-20` | Destroy approximately 20 edges |
| `whole-route` | Rebuild one entire ship route, including alternative allowed origins |
| `multi-ship` | Rebuild a bottleneck and another high-variance or arrival-boundary ship together |

The retained default pool is `local segment-5 segment-10 segment-20`. A three-seed all-operator pilot found useful improvements from these operators; 3-edge repair produced no candidates, while whole-route and multi-ship reconstruction produced feasible but non-improving alternatives and consumed substantial time. Those operators remain available explicitly and are tested. This is evidence for the supplied instance and short budgets, not a claim that they are never useful.

To investigate every implemented neighborhood:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --search-mode lns --lns-operators local segment-3 segment-5 segment-10 segment-20 whole-route multi-ship --max-runtime 600 --output results-lns-all
```

Segment repair uses bounded bidirectional labels with signed temporal resources, an exact hop allowance, visited-node exclusions, and a preserved incumbent corridor. A replacement may use one fewer through two more edges, subject to the remaining jump budget. It filters reconstructed routes by float32 arrival time before complete-fleet evaluation. It is a heuristic constrained path search, not an exact shortest-path certificate. Whole-route repair uses variance-weighted suffix trees plus randomized temporal routing. The suffix cache is keyed by the exact reserved-node set; it never reuses an invalid blocked-node tree. Multi-ship proposals are committed together only after the whole fleet improves.

Adaptive selection first samples every enabled eligible operator, then weights operators by their accepted primary/secondary improvements and relative objective gains, adjusted by fixed work-cost priors. Measured runtime is recorded but does not drive random choices, preserving deterministic fixed-trial continuation. If enabled segments are too large for a selected short route, the local operator is a fallback.

`report.json` and `checkpoint.json` contain `search_mode`, `lns_operators`, `operator_stats` and current `operator_weights`. Each operator records calls, generated/evaluated/feasible fleets, accepted primary/secondary moves, objective gain, failures, timeouts, elapsed seconds, destroyed-neighborhood size and accepted changed edges. `ships_repaired` records the scope of completed repair attempts; it is not the count of accepted ship changes. Interrupted partial trials update only timeout/runtime telemetry; routes, random state and adaptation decisions roll back.

The benchmark tool archives source text/hashes and environment, preserves every existing solution artifact, uses separate pilot and evaluation seeds, rotates arm order, saves every improved incumbent, and officially verifies final results:

```powershell
.venv/Scripts/python.exe benchmark_lns.py --modes lns-all --seconds 30 --seeds 0 1 2 --output benchmark-lns-pilot-new
.venv/Scripts/python.exe benchmark_lns.py --modes previous lns --seconds 30 --seeds 10 11 12 13 14 15 16 17 18 19 --output benchmark-lns-new
```

Both evaluation arms start from the same fixed feasible solution and receive equal search budgets. Graph/evaluator setup and final checks are extra; candidate validation and checkpoint writes count against search time. Short cooperative deadline overruns are recorded. See [LNS_OPTIMIZATION.md](LNS_OPTIMIZATION.md) for the algorithm investigation, operator evidence and completed benchmark results.

The independent comparison used **10 held-out seeds, 30 seconds per arm**. LNS won **10/10** pairs: mean objective **407.726685** versus **426.319380** for the previous bottleneck optimizer. That study's best score was **393.8633483630838**, independently ESA-verified. **69 tests passed at that stage**, and existing solution artifacts were preserved. Timings include small cooperative overruns; a completed checkpoint was recovered after one Windows final-export error, with provenance documented in the report.

Continue the current best solution and its adaptive state in `results/`:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results/checkpoint.json --max-runtime 600
```

## Bottleneck-driven warm optimization

The ESA objective is `10000 * max(ship_variances)`. The default policy for a **new** warm search is now `bottleneck`: nine out of ten trials target ships at or above 95% of the current maximum variance. The least-served eligible ship is selected first, with higher variance breaking equal service counts. This includes exact ties and near ties. The remaining tenth trial explores the least-served ship in the fleet. The 95% threshold and 90% allocation are heuristic search settings, not ESA constraints.

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --ship-policy bottleneck --max-runtime 600 --output results-bottleneck
```

Each trial recalculates priorities from the current complete-fleet report, generates alternatives for the selected ship, and checks the full fleet's origins, directed paths, arrival spread and chronological penalties. An accepted move must improve `(official objective, descending sorted ship variances)` lexicographically. This permits reducing a second tied bottleneck while the objective remains unchanged, without permitting an increase in the official objective. Every accepted incumbent is independently checked by ESA. Experimental runs checkpoint all accepted moves; `results/` checkpoints only strict objective improvements. Single-ship arrival bounds are derived from all other ships' current arrivals.

The first visit to each selected ship, and every 32nd subsequent visit, performs local polishing; other visits use the existing randomized segment reconnect search. The route neighborhoods remain conservative: this change reallocates search effort rather than implementing global routing or a new sharing model.

`--ship-policy round-robin` retains the previous warm search for comparison. Resume retains a checkpoint's saved policy. Checkpoints created before policy metadata existed retain the legacy round-robin policy unless explicitly migrated:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results/checkpoint.json --ship-policy bottleneck --max-runtime 600 --output results-bottleneck-resumed
```

The selected policy, per-ship selection/acceptance counts, objective-setting ship counts and candidate diagnostics are saved with the random state. Diagnostic counters cover completed trials: `generated` counts all returned proposals, including unchanged routes; `evaluated` counts changed complete-fleet candidates; `accepted + rejected = generated`. Rejection counters separate unchanged routes, invalid origins/paths, arrival violations, and remaining non-improving/unselected proposals. `individual_improvements_without_global_gain` counts feasible candidates that reduce the modified ship's penalized variance without strictly lowering the fleet objective; some are accepted as secondary improvements. Interrupted partial trials do not commit their counters or random state. Legacy checkpoints start these new counters at zero when first loaded.

Run the matched-budget benchmark in a fresh directory:

```powershell
.venv/Scripts/python.exe benchmark_bottlenecks.py --seconds 20 --seeds 0 1 2 3 4 5 6 7 8 9 --output benchmark-bottlenecks-new
```

It compares the original from-scratch solver, the previous warm scheduler, and the bottleneck policy with the same per-arm wall-time search budget. Both warm policies start from the same existing feasible NPY. Initial graph/database loading and initial/final official checks are reported separately from search; candidate ESA checks and checkpoint writes count against warm search time. The original solver's per-run sparse index construction is included in its budget. A reused feasible initial solution is an advantage of warm-start, so the two warm arms are the controlled comparison of scheduler behavior. Execution order rotates across seeds. Raw metadata, input hashes, per-seed scores, stage timings, route/edge audits and complete checkpoints are retained. `best.json` points to the best feasible result without overwriting existing solutions. See `BOTTLENECK_OPTIMIZATION.md` for measured results and limitations.

The completed benchmark covered **10 seeds, 3 arms, 20 seconds per arm**. Bottleneck warm search averaged **429.755076**, versus **430.867451** for previous warm search, winning 9 of 10 paired seeds. That study reached **428.2623813014652**, with all endpoints ESA-validated and existing results unchanged. At that stage, **48 tests** passed. Its raw outputs were later removed during cleanup. The current winning optimization run can be resumed with:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results/checkpoint.json --max-runtime 600 --output results-bottleneck-next
```

Detailed per-ship costs, rejection counts, timing tables, caveats and ranked next steps are in [BOTTLENECK_OPTIMIZATION.md](BOTTLENECK_OPTIMIZATION.md).

## Checkpoints and interrupted runs

Experimental warm runs save `checkpoint.json`, `solution.npy`, `submission.json` and `report.json` before editing routes, on accepted improvements, at `--checkpoint-interval` seconds (default 30), and on normal completion. In `results/`, writes occur only when the official objective strictly improves; checkpoints therefore contain the search state at that improvement. Resuming after an equal-score run restarts from the last saved improvement. A checkpoint contains the best chromosome, random generator state, completed iteration count, cumulative search time, original baseline score, protected input path, and database/evaluator SHA-256 hashes. Reports include `initial_score`, the current invocation's `loaded_score`, `official_fitness`, `official_validated`, `iterations`, `elapsed_search_seconds` and `interrupted`.

Resume the checkpoint with a fresh runtime budget:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results/checkpoint.json --max-runtime 600
```

Resume defaults to the checkpoint's directory and restores its seed, random stream and iteration position; `--seed` does not reset a resumed run. Database/evaluator hash mismatches are rejected. Resuming an older checkpoint cannot overwrite a better existing exported solution; load that better NPY into a fresh output directory instead. Use the same Python, dependency and solver versions for reproducible trial sequences. `--initial-solution` and `--resume` are mutually exclusive: loading a NPY starts a new search stream, while a checkpoint continues the saved stream.

Press **Ctrl+C during optimization** to stop and officially validate the best incumbent (exit code 130). It is saved subject to the destination's improvement rule. After a hard termination, resume the last committed checkpoint. A partial proposal without an accepted incumbent is discarded and retried from its saved random state. Accepted incumbents meeting the destination's saving rule are immediately checkpointed; a hard termination may lose work since the last completed checkpoint.

Files are written through flushed temporary siblings and atomic replacement. `checkpoint.json` is committed first and is the authoritative recovery record: if termination occurs between the other exports, resume reconstructs them from that checkpoint. The four output files are not a single filesystem transaction. An OS lock prevents two optimizers from writing the same directory and is released automatically when a process dies; the small `.optimizer.lock` file can remain on disk. Resume can use a fresh `--output` directory if desired.

The official evaluator dependencies are mandatory for warm-start; validation is never silently skipped. The standalone evaluator also reproduces float32 window subtraction, including nonrepresentable values such as 0.6. See `OPTIMIZATION_PLAN.md` for the original analysis, baseline and remaining search limitations. These heuristics cannot guarantee that a given runtime budget produces an improvement.

The earlier warm-start verification run passed **35 automated tests** with the official dependencies installed. On the full database, an 8-second warm search followed by a 5-second checkpoint resume improved the baseline objective from **431.51475976628717** to **431.036939007754**. The original baseline hashes remained unchanged, and the original solver ran with packages disabled (`python -S`), reproducing its first-restart score **437.71054453827674**. That older result directory was later removed after better solutions were retained. Continue from the current best checkpoint with:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results/checkpoint.json --max-runtime 600
```

## Retained results and cleanup

`results/` contains the best officially feasible solution and its adaptive checkpoint.
The current winner is from the arrival-window study (LNS, seed 13, objective
318.7062928282103); the previous Kaggle incumbent is preserved in Git history. The redundant `results-lns-best/`,
`results-performance-best/` and raw benchmark directory were removed only after
checking the consolidated NPY, submission, checkpoint and report against the official
evaluator. Temporary results, benchmarks, caches and atomic-write files are ignored
by Git.

Written optimization reports and `PERFORMANCE_RESULTS.json` preserve historical
findings and provenance. Their original starting solutions and raw artifact paths
may no longer exist. All benchmark/profiler defaults now use `results/solution.npy`;
reproducing historical comparisons requires restoring their original inputs.

## Performance and independent workers

Warm-start and LNS now use NumPy label expansion, bounded route caches and incremental full-fleet evaluation by default. They preserve float32 arrival rounding, chronological shared-node penalties and the minimax objective. The reference backend remains available for comparisons; the original multistart solver remains dependency-free.

```powershell
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --search-mode lns --workers 2 --seed 42 --max-runtime 300 --output results-parallel
.venv/Scripts/python.exe wormhole_solver.py --resume results-parallel/checkpoint.json --max-runtime 300
```

`--workers` defaults to **1**. More workers increase CPU consumption and may give a worse final score than one worker under the same wall-clock budget. Use the measurements in [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md) to choose a worker count. Workers optimize independently from the same incumbent; the coordinator retains the best feasible fleet using the objective followed by the sorted variance vector. It loads the official NetworkX evaluator once. Workers share a read-only, memory-mapped CSR graph and never construct their own NetworkX graphs.

The final five-seed study measured **4.28×** more feasible evaluations per second for the optimized single worker, with mean objective **357.146945** versus **380.822028** for the equal-budget reference. Four workers evaluated more candidates but produced worse scores than one optimized worker on those five seeds. The best feasible result across the 20/30-second studies, **341.5934251552244**, is separately ESA-verified in `results/`. **88 tests pass on Windows and Ubuntu/Linux.** Worker native numerical thread pools are limited to one thread to avoid unused memory reservations; the coordinator's environment is restored after spawning.

| Argument | Meaning |
| --- | --- |
| `--workers N` | Number of independent warm-start workers; resume restores the saved count when omitted |
| `--seed S` | Base seed; worker zero keeps this stream and other streams use stable SHA-256-derived seeds |
| `--worker-seeds S1 S2 ...` | Supply exactly one distinct integer seed per worker; actual seeds are recorded in checkpoints/reports |
| `--backend optimized` | NumPy expansion plus exact incremental evaluation, with Python fallback if NumPy is unavailable |
| `--backend python` | Lazy path construction and incremental evaluation without NumPy expansion |
| `--backend reference` | Original eager Python expansion and complete evaluation of each candidate fleet |
| `--graph-cache DIR` | Writable shared graph cache, default `.performance-cache/graphs` beside the scripts |

These options apply to warm-start/resume mode. The graph cache is keyed by database SHA-256 and format/byte order, checked for corruption, and safe to reuse between runs. It contains generated data and is ignored by Git. An incompatible or corrupted cache fails explicitly; choose a fresh cache directory to rebuild it.

Parallel checkpoints preserve **every** worker's routes, random state and adaptive operator history. Resume requires the saved worker count and seeds. To change the portfolio size or seeds, start a fresh run from its exported `solution.npy`. A computational budget of zero still validates the incumbent; it exports only if the destination permits it. Ctrl-C requests cooperative worker checkpoints. Abrupt process death can lose work since the last completed checkpoint, while leaving its verified solution resumable. Worker failures are reported rather than treated as a successful search.

Seeds reproduce streams and fixed-trial runs. Wall-clock limits can stop at different trial counts because of operating-system scheduling. Programmatic `run_warm_start(..., max_iterations=N)` applies the limit **per worker** and is useful for exact reproducibility checks. Single-worker legacy checkpoints remain supported. Reports include invocation search counters, worker seeds, CPU time and sampled process-tree memory; ordinary top-level diagnostics retain the champion's own search history.

On Kaggle/Linux, run from an importable script with the usual `if __name__ == '__main__':` entry point. Include the repository's `results/` folder in the Kaggle dataset. For a read-only dataset checkout, choose writable output and cache paths. The first invocation initializes `/kaggle/working/results`; subsequent invocations should load `/kaggle/working/results/solution.npy` or resume its checkpoint to retain further improvements:

```bash
python /kaggle/input/YOUR_DATASET/wormhole_solver.py \
  --database '/kaggle/input/YOUR_DATASET/database (1).npz' \
  --initial-solution /kaggle/input/YOUR_DATASET/results/solution.npy \
  --search-mode lns --arrival-strategy adaptive --workers 1 --seed 42 --max-runtime 300 \
  --graph-cache /kaggle/working/wormhole-graph-cache \
  --output /kaggle/working/results
```

For profiling and paired benchmarks, choose fresh output directories:

```powershell
.venv/Scripts/python.exe profile_optimizer.py --backend reference --trials 300 --seed 42 --output benchmark-profile-reference
.venv/Scripts/python.exe profile_optimizer.py --backend optimized --trials 300 --seed 42 --output benchmark-profile-optimized
.venv/Scripts/python.exe benchmark_performance.py --initial-solution results/solution.npy --seeds 0 1 2 3 4 --seconds 30 --workers 1 2 4 --trials 300 --output benchmark-performance-new
```

The profiler writes `cpu.pstats`, a readable `cpu.txt`, and memory/setup measurements. The benchmark rotates arm order across seeds, verifies exact fixed-work trajectories, measures evaluated and feasible candidates per second, records search time separately from invocation/setup time, validates resulting solutions with ESA and hashes existing solution artifacts to confirm preservation. Raw benchmark/checkpoint files are ignored by Git; the findings are documented in [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md).

## Algorithm

1. Load the directed graph into compact sparse arrays using a numeric NPY/NPZ reader that does not allow pickle. Cast edge statistics and ship delays to float32, as the supplied evaluator does.
2. Choose a common arrival interval slightly narrower than the allowed window, leaving a margin for float32 rounding. Vary its centre between restarts.
3. Route the ships with the largest required time corrections first. Before routing each ship, build a minimum-variance suffix tree to the destination, excluding the other ships' reserved black holes. Dijkstra uses positive **variances** as weights; negative temporal means remain valid.
4. Construct randomized walks from the ship's allowed origins. Select edges by useful temporal offset per unit variance, increasing the required progress when the remaining jump budget is tight. Finish along the suffix tree once that gives an arrival in the common interval.
5. Reduce cost by replacing two-edge segments with cheaper one-edge or two-edge segments that preserve the arrival interval. Reserve the resulting route's nodes before constructing the next ship.
6. Evaluate the complete fleet with the challenge's actual minimax objective and retain the best feasible fleet across restarts.

All constructed routes are simple and share only the destination. This avoids exponential visit penalties, but restricts the search: an optimal solution might benefit from some sharing. The standalone evaluator supports shared nodes, repeated nodes and negative offsets, and applies the full chronological visit penalty, capped at `10^10`.

The encoded chromosome has one fixed-size block per ship. Each block contains the origin and intermediate nodes, followed by zero padding. The destination is implicit and is **not** stored as the final node of a block. A block can encode exactly `jump_limit` jumps, including the final edge to the destination. Paths in `report.json` include the destination for readability.

## Validate and test

Evaluate an existing result without running the optimizer:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --validate results/solution.npy
.venv/Scripts/python.exe wormhole_solver.py --validate results/submission.json
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

For an independent comparison against the original ESA evaluator:

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-validation.txt
.venv/Scripts/python.exe validate_official.py results/solution.npy
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

`official_validation.py`, shared by warm-start and `validate_official.py`, loads the supplied `.py.txt` file and skips only its final global instantiation (which references a missing default database directory), and instantiates the original class with the local database. It compares all four fitness-vector entries. The original NetworkX evaluator needs substantially more memory than the sparse solver for the two-million-edge graph.

Tests cover temporal compensation, directed-edge constraints, origins, chromosome encoding, jump limits, infeasible routes, malformed input, NPY compatibility, capped visit penalties, warm-start non-regression, periodic atomic checkpointing, concurrent writers, partial export failures, interruption recovery, random-state resumption, output protection and the CLI. With validation dependencies installed, they also compare negative-time revisits, tied visits and the penalty cap against the original evaluator.
