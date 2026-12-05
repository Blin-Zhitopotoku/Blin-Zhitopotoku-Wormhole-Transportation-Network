# Simulated annealing in LNS

## Objective and two distinct states

ESA minimizes `J(x) = 10000 max_i V_i(x)`, subject to valid origins, directed
paths, at most 500 jumps per ship and an arrival spread of at most `W`.
The exact fleet evaluator includes chronological shared-node penalties.

Annealing keeps a **current walk state** `x` and an independent **best feasible
state** `b`. LNS proposals are generated from `x`; `search.report` and
`state.chromosome` always refer to `b`. Every feasible proposal that improves
`(J, descending sorted ship variances)` is checked with ESA before replacing
the best, even if the walk selects a different proposal. Thus:

`b_next = min_lex(b, all newly evaluated feasible proposals)`.

This invariant makes the saved best monotonically non-worsening. NPY, submission
and top-level report always describe that verified feasible best. Checkpoints
also store the exploratory current chromosome, which is never used as a
submission without independently satisfying the incumbent acceptance checks.

## Acceptance energy

For feasible-only annealing, use the energy

`E(x) = J(x) + 0.01 (10000 / n) sum_i V_i(x)`.

The mean-variance term supplies a small gradient on minimax plateaus. It is at
most 1% of `J` for feasible nonnegative variances, but it can affect acceptance
when primary objectives are very close. It is an exploration surrogate, not a
replacement for ESA's objective: the separate best still uses the original
lexicographic minimax ranking.

For a changed candidate `y`, let `delta = E(y)-E(x)`. Accept it with probability

`P(accept) = 1` for `delta <= 0`, otherwise `exp(-delta/T)`.

The implementation compares `log(U)` with `-delta/T` for uniform `U`, avoiding
exponential overflow/underflow. All candidates in a returned pool are evaluated
for possible best updates; the walk samples one eligible candidate uniformly
before this acceptance test. Invalid origin/path/jump proposals remain forbidden.

LNS proposal generation and operator adaptation are asymmetric. This is a
Metropolis-style optimization heuristic, not a claim of exact Boltzmann sampling
or a detailed-balance proof. Finite budgets, reheating and changing temperatures
also preclude a classical asymptotic convergence guarantee.

## Temperature adaptation and stagnation

* Initial temperature is configurable in objective units. Its default is
  `T0 = 0.005 J(b_initial)`.
* Retain at most 64 observed nonzero absolute energy changes. Every 16 such
  observations, set a reference scale `T_target = median(abs(delta)) / -log(0.25)`.
  A positive change equal to that median would have acceptance probability 1/4
  at that reference scale. Negative observations also contribute magnitudes;
  this estimate is heuristic and is not a fitted acceptance-rate guarantee.
* Clamp the reference target to `[0.02 T0, 20 T0]`, and blend in log space:
  `log(Tbase_new) = 0.8 log(Tbase_old) + 0.2 log(T_target)`.
  Recalibration changes scale without resetting the cooling clock.
* Cool on changed-candidate pools, not on empty trials. With cycle counter `k`
  and rate `r` (default 0.995), schedules are:
  geometric `T = Tbase max(0.01, r^k)`;
  linear `T = Tbase max(0.01, 1-k(1-r))`;
  logarithmic `T = Tbase / (1+100(1-r) log(1+k))`.
* After 500 completed trials without a best-ranking improvement, reheat by
  multiplying `Tbase` by 1.5, capped at `20 T0`, and reset the cooling cycle.
  Every third reheat restarts the walk from its best feasible fleet, avoiding
  indefinite drift while allowing a new stochastic trajectory.

Temperature, observations, current and best chromosomes, stagnation counters,
random stream and operator state are checkpointed. Current paths and constraints
are recomputed when loading a checkpoint. Interrupted partial trials roll back
the walk, temperature, observations and RNG, while timeout telemetry may change.
Independent workers keep their own walk and best; the coordinator still receives
and officially verifies only their feasible best candidates.

The existing permanent-output rule still applies: `results/` is written only
when its primary objective strictly improves. Unsuccessful walk progress is not
saved there. Use a fresh ignored `--output results-annealing` directory if periodic
checkpoints of the ongoing walk are needed, then resume that checkpoint.

## Neighborhoods and a fair control

The original segment LNS operators only generate cheaper segments. Merely adding
a temperature to that implementation would not enable an uphill walk on disjoint
routes. For annealing, their proposal cost budget is 1.15 times the removed
segment's variance. At most eight alternatives are returned: up to four cheapest
and four sampled alternatives. This permits cost increases without constructing
a separate routing algorithm. Local polishing remains greedy; all existing LNS
operators still work with the acceptance layer.

The `greedy-expanded` control uses exactly this expanded proposal rule but keeps
greedy acceptance. It separates the effect of acceptance from the effect of the
larger neighborhood. The original `greedy` mode keeps its proposal sequence and
its route-cost limits.

Existing diagnostic `accepted` and LNS reward fields count **best updates**.
Annealing's `current_moves`, `uphill_moves` (energy), `worse_objective_moves`,
`infeasible_moves` and unique-state counters measure the walk separately.
Unique-state SHA-256 sets are bounded at 4096 entries; counts are lower bounds
if that cap is reached. Current states returned to by an explicit reset do not
count as newly accepted proposals.

## Constraint-violation experiment

An explicitly experimental variant relaxes synchronization only. Its energy adds

`rho max(0, spread(x)-W) / W`, with default `rho = 4 J(b_initial)`.

The actual normalized violation uses the exact evaluator's fourth fitness
component, including its float32 subtraction. The proposal bounds are relaxed
by `0.02 W`, and the complete fleet must have violation at most `0.02 W`.
Origins, directed paths and chromosome/jump validity remain hard constraints.

This finite penalty encourages restoration of synchronization while allowing
small temporary violations. It does not guarantee feasibility or a constrained
global optimum. The independent best-feasible archive is what guarantees a
feasible exported endpoint. An infeasible current state can be checkpointed for
resumption but cannot replace `solution.npy`, `submission.json` or their report.

## Usage

```powershell
python wormhole_solver.py --search-mode lns --acceptance annealing --max-runtime 600
python wormhole_solver.py --search-mode lns --acceptance annealing --initial-temperature 1 --cooling-schedule geometric --cooling-rate .995 --stagnation-trials 500 --max-runtime 600
```

New runs default to greedy acceptance. Resume retains the saved policy and
temperature state. To migrate a legacy checkpoint, supply both
`--search-mode lns --acceptance annealing`. Loading a best NPY starts a fresh walk
and random stream. `--no-temperature-calibration` disables observed-scale tuning.
`--annealing-violations` enables the constraint experiment; it is never the
default. `--violation-penalty` changes its positive weight.

## Equal-budget experiments

The repository checkout started with score 320.9232724566391 in `results/`, but
the earlier **318.7062928282103** winner was intact in the ignored arrival-study
archive. This stronger feasible solution is the common input to all arms.

```powershell
python benchmark_lns.py --initial-solution benchmark-arrival-study/seed-13/arrival-lns/solution.npy --modes lns greedy-expanded annealing annealing-penalty --seconds 30 --seeds 10 11 12 13 14 --output benchmark-annealing-study
```

All arms start from the same NPY and new seed streams. Each receives the same
wall-clock search allowance; arm order rotates. Initial graph construction and
validation are outside the allowance, candidate validation/checkpoint writes
are inside, and mandatory final ESA validation follows it. Cooperative overruns
are recorded. Runs are sequential to avoid CPU contention between arms.
Source text/hashes, packages, input hashes, traces, full states and protection
audits are saved in the ignored benchmark directory. Compact results are retained
in `ANNEALING_RESULTS.json`. A development pilot is excluded from held-out results.

Retention requires better final feasible quality **or** repeatedly broader
feasible exploration than the matched greedy control. More infeasible states
alone are not evidence that allowing violations is beneficial. If only
exploration improves, retain annealing as opt-in, not as a proven quality upgrade
or a new default.

## Results

The study completed **five held-out seeds (10–14), four arms, 30 seconds per
arm**. Actual search times were 30.0001–30.0011 seconds. All 20 endpoints passed
the unchanged official ESA evaluator, and every input-preservation audit passed.

| Policy | Mean / best primary objective | Median distinct feasible walk states |
| --- | ---: | ---: |
| Original greedy LNS | 318.7062928282103 | 2 |
| Greedy, expanded proposals | 318.7062928282103 | 2 |
| Feasible-only annealing | 318.7062928282103 | 25 |
| Annealing with time penalties | 318.7062928282103 | 1 |

The feasible-only walk visited **33, 24, 28, 22 and 25** distinct feasible states,
versus **2, 3, 1, 3 and 0** for the matched expanded-neighborhood greedy control.
It accepted **14, 10, 9, 3 and 7** increases in the official objective. Its
largest objective excursions above the best were about 1.71–3.00 points, while
the independent saved best never worsened. Median feasible exploration was
12.5 times the control's median, satisfying the explicit exploration criterion.
This is evidence of broader feasible exploration, **not a demonstrated primary
quality improvement**. Annealing remains opt-in; greedy remains the default.

The penalty variant made **386 accepted walk moves**, of which **382 were
infeasible**. It found no primary improvement and few distinct feasible states.
These experiments do not support enabling it in normal runs. The explicitly
experimental flag and benchmark arm remain available for reproducing the
negative result and testing export safety; no benefit is claimed for other
penalty weights or longer budgets.

Some controls and annealing runs improved secondary variance rankings. The
strongest final lexicographic ranking among the archived initial winner and
all study endpoints came from **annealing seed 14**. It was independently
rechecked in a fresh ESA evaluator and preserved in `results/`, with fitness
`[318.7062928282103, 0, 0, -0.00007891654968261719]`, arrival spread
0.9999210834503174 and maximum jumps 352. Its primary score ties the prior
arrival-study winner; it must not be described as a new primary-objective gain.

The final test suite passed **110 tests**. Tests cover acceptance probabilities,
all cooling schedules, calibration, stagnation/reheating, an actual higher-cost
segment proposal, a synthetic uphill barrier followed by a better feasible
solution, internal constraint violations, official feasible-only exports,
checkpoint validation/resumption, interrupted-trial rollback, CLI configuration
and independent annealing workers.

Measured source text/hashes are archived with the study. After measurement,
small changes completed best-update edge telemetry, independent chromosome
copies on restarts, a best/current class docstring, and coordinator cache refresh
for a worker's exploratory report. Proposal and acceptance decisions in the
measured single-worker runs are unchanged. Both measured and delivered source
hashes and the differences are recorded in `ANNEALING_RESULTS.json`. The
17 annealing-specific tests were rerun after the final copy-isolation change.
The promoted checkpoint also passed a zero-budget CLI resume without changing
any saved artifact bytes.
