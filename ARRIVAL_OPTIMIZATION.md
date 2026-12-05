# Arrival-time window investigation

The ESA constraint limits the spread of the fleet's arrivals to `window` (1 on
this database). There is no absolute deadline and no free waiting variable. A
ship's arrival is its delay plus the float32 sum of its route's edge means.
Changing an arrival requires changing a route. Negative temporal means are valid.

## Previous behavior

The original multistart constructor chooses the midpoint of the minimum and
maximum ship delays on its first restart. Later restarts add uniform jitter of
at most 0.04 times the window width. Its construction interval is slightly
narrower than the allowed spread. It rebuilds routes for each restart and does
not learn a relationship between interval position and fleet variance.

Warm search moves one ship within `[max(other arrivals)-window,
min(other arrivals)+window]`. The regular LNS segment operator uses the same
bounds. Whole-route repair also respects the unchanged ships. Multi-ship repair
samples an interval that contains the remaining ships, without retaining window
quality observations. These methods can gradually move the fleet, but its
boundary ships can prevent useful changes that need simultaneous repairs.

The starting Kaggle incumbent for this investigation has objective
**320.9232724566391**, spread **0.9998852014541626**, and arrival extremes
**-0.5086054801940918** and **0.4912796914577484**. Its extreme-midpoint centre
is **-0.008662894368171692**. Only about 0.000115 of spread slack remains.
Moving its window later relaxes the correction needed by late ships while
tightening the early ships' corrections. Which tradeoff wins depends on real
routes, node sharing penalties and the maximum variance across all ships.

## Implemented strategy

The implementation extends `lns.py`, `warm_start.py`, the existing parallel
coordinator and CLI. It adds no separate executable or external dependency.
The previous route search remains available unchanged with the strategy off.

1. **Coarse to fine.** Sample the current extreme-midpoint and offsets of
   +/-0.25 and +/-0.5 window widths. Every fourth completed window probe adds
   neighbours of the best observed centre. Spacing halves down to 1/512 of a
   window. Also sample the updated fleet midpoint. Retain at most 33 records.
2. **Adaptive sampling.** Prefer observed lower feasible objectives with a
   visit-dependent exploration bonus and failure penalty. Every fifth probe
   explores a less-visited eligible window. Failed attempts receive exponential
   cooldown, capped at 64 probes. Failed finite searches are not infeasibility
   certificates and do not permanently exclude a window.
3. **Reuse.** Keep at most 12 real alternatives per ship, selecting cheaper
   routes within arrival buckets of width `window/128`. Ordinary local and LNS
   proposals can populate the archive, even if a proposed fleet is rejected.
   Reuse compatible routes first; reserve unchanged ships' nodes and then those
   of repaired ships. The archive is a heuristic sample, not a complete Pareto set.
4. **Joint repair.** Move ships outside the proposed interval together with a
   selected bottleneck. Polish existing routes and reconnect incumbent segments
   of up to 20 edges. A boundary route can increase in variance provided its raw
   variance stays below the current fleet maximum. The full fleet must improve
   the existing objective/sorted-variance ranking before it becomes incumbent.
5. **Work limits.** At most four ships are repaired together. Screen intervals
   needing too many changed ships or a displacement outside the bounded segment
   repair's useful scale. Do not rebuild full suffix trees for each window.
   Each repair probe has a cooperative 0.15-second allowance. Window probes are
   eligible every 16 trials and target 12% of measured search work after the
   initial probe. Route archive overhead is included in total search time.
6. **Exact checks.** Proposal bounds use a small interior margin. Final arrivals,
   origins, edges, jump counts and chronological penalties use the exact fleet
   evaluator. Official ESA validation checks every accepted single-worker
   incumbent and every final result. In parallel mode the coordinator verifies
   worker incumbents with ESA, as before.

The sampler, observations, random stream and route archive are checkpointed.
Archived path values and costs are recomputed/checked when loading a checkpoint.
An interrupted partial trial rolls back its sampler, route archive, RNG and
incumbent; timeout telemetry can change. A completed per-window timeout records
an unsuccessful probe and retains the incumbent. Runtime-based work sharing and
cooperative cutoffs do not promise identical trial sequences across machines.

Reports omit the archived paths but include window observations, archive size
and measured work share. Permanent `results/` still changes only for a strictly
better officially feasible objective. Experimental outputs retain full periodic
checkpoints, including secondary improvements and unsuccessful window learning.

## Reproduce the comparison

All arms start from the same saved NPY with new random streams. Rotate arm order
across seeds. Count candidate ESA validation and checkpoint writes inside search
budgets; load the graph and initial evaluator beforehand, and perform mandatory
final validation afterward. The benchmark archives source text/hashes, input
hashes, package versions, trajectories and complete final checkpoints. Its final
preservation audit checks existing solution artifacts before any deliberate
promotion of a new best into `results/`.

```powershell
.venv/Scripts/python.exe benchmark_lns.py --modes previous lns arrival-local arrival-lns --seconds 30 --seeds 10 11 12 13 14 --output benchmark-arrival-study
```

`previous` is the prior local warm optimizer; `lns` is prior default LNS.
`arrival-local` and `arrival-lns` enable the adaptive window work in those
respective algorithms. The source and input hashes recorded with a study define
that comparison; after promoting a new best, restore the Kaggle NPY from Git
commit `f18bb60` to reproduce the same starting point. The benchmark stores its
input hashes and final arm solutions; the original input is also still present
in unchanged control arms in the raw study.

Fixed-centre diagnostic arms spend their full search budget on joint window
probes. This measures the bounded repair's ability to find competitive fleets
in each region, rather than the quality of mixing it with regular LNS:

```powershell
.venv/Scripts/python.exe benchmark_lns.py --modes lns --window-centres -0.04 -0.016475394368171692 -0.008662894368171692 -0.004756644368171692 0 0.02 --seconds 10 --seeds 20 21 --output benchmark-arrival-windows
```

For these arms, inspect each window's `best_score` and `feasible` count. A final
fallback objective alone does not mean that the corresponding centre produced
that objective. `best_score: null` means no compatible feasible fleet was
reconstructed there. The diagnostic centres were chosen after inspecting the
pilot; they are exploratory, not an independent confirmation of an optimum.

## Results

The main study completed **five seeds (10–14), four arms, 30 seconds per arm**:

| Algorithm | Mean objective | Best objective | Wins / ties / losses against its prior version |
| --- | ---: | ---: | ---: |
| Previous local warm search | 320.923272457 | 320.923272457 | — |
| Adaptive windows + local | 319.987309913 | 318.896489198 | 3 / 2 / 0 |
| Previous LNS | 320.923272457 | 320.923272457 | — |
| Adaptive windows + LNS | 320.075180636 | 318.706292828 | 2 / 3 / 0 |

All 20 final endpoints passed the unchanged official ESA evaluator, and all
protected input hashes were unchanged. The best main-study fleet is from LNS
seed 13: **318.7062928282103**, about **0.691%** below the Kaggle incumbent.
Regular route repair contributes after a successful window move: in that run
the window step gained about 1.9644 objective points and subsequent LNS repair
gained another 0.2526.

Window work consumed **11.98–12.08%** of measured search-step time. Both enhanced
arms performed fewer ordinary trials. The useful outcome was escaping a plateau,
not increased raw throughput. Every accepted window move in this study used a
centre of **-0.004756644368171692**, a shift of +1/256 from the initial centre.
This region was useful across three seeds; some seeds still failed to find an
improvement within their budget.

Five short-budget seeds are limited evidence. Two-sided exact paired sign tests
give p=0.25 for local and p=0.5 for LNS, excluding tied pairs. These results do
not establish statistical significance or a universal optimal arrival window.
The new strategy remains opt-in for new searches, and resumes retain the saved
setting. A two-seed development pilot was excluded from this comparison because
implementation details changed during that pilot.

Raw benchmark directories are temporary and ignored by Git. Compact results,
input/source hashes and final window observations are retained in
`ARRIVAL_RESULTS.json`.

### Fixed-centre follow-up

Two further seeds (20 and 21) received **10 seconds per centre**, plus an equal
10-second LNS control each. All 14 endpoints were officially validated and the
preservation audit passed. Per-window compatible best scores were:

| Centre | Seed 20 | Seed 21 |
| --- | ---: | ---: |
| -0.040000 | none found | none found |
| -0.016475 | none found | none found |
| -0.008663 (starting centre) | 320.923272457 | 320.923272457 |
| -0.004757 | 319.781505277 | 318.853254685 |
| 0.000000 | none found | 320.906961169 |
| 0.020000 | none found | none found |

Both LNS controls retained 320.9232724566391. The region near -0.004757 was more
productive than the starting centre in both diagnostic seeds and yielded every
accepted window move in the main study. This supports preferential sampling
near that region for this incumbent and repair method. A broad exhaustive scan,
unrestricted fleet rebuild, or global optimum certificate was not attempted.
The four-ship cap and small reconnection neighbourhoods limit what can be inferred
from unsuccessful distant centres.

After both studies finished and their input-preservation audits passed, the
overall winner was reloaded into a **fresh official evaluator** and promoted
through the guarded publisher into `results/`. Its full fitness is
`[318.7062928282103, 0, 0, -0.00007891654968261719]`, arrival spread is
0.9999210834503174, and maximum jumps are 351 (limit 500). Its NPY, submission,
report, adaptive checkpoint and verification hashes agree. The original Kaggle
incumbent remains recoverable from Git commit `f18bb60`.

The final suite passed **102 tests**, including an officially validated joint
move that increases one ship's variance while lowering the fleet maximum,
interruption rollback, archive validation, legacy behavior and parallel adaptive
workers. A zero-budget CLI resume of the promoted checkpoint also passed and
left every saved artifact byte unchanged.
