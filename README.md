# Wormhole Transportation Network solver

An executable heuristic solver for [ESA's SpOC 2 challenge](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About), using the database and original evaluation code included in this repository.

The solver finds routes for all 12 ships, synchronizes their expected arrivals within the database's time window, and minimizes the largest ship variance found during the search. It validates every candidate fleet before accepting it. This is a stochastic optimization method, with no guarantee of global optimality or feasibility on arbitrary replacement databases.

## Install and run

The original multistart solver uses only Python's standard library. Warm-start optimization additionally requires the official evaluator's packages from `requirements-validation.txt`. With Python 3.11 or newer installed, run:

```powershell
python wormhole_solver.py
```

If you manage Python with [uv](https://docs.astral.sh/uv/), these commands create and use an isolated Python environment on Windows:

```powershell
uv venv --python 3.13
.venv/Scripts/python.exe wormhole_solver.py
```

On Linux/macOS, use `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

The default database is `database (1).npz`, resolved relative to the script. New multistart runs write to `results-new/` by default; warm-start runs use `results-warm/`. The committed `results/` baseline is protected from overwrite. Output files are:

| File | Contents |
| --- | --- |
| `solution.npy` | The 6,000-integer decision vector |
| `submission.json` | The challenge's JSON submission format |
| `report.json` | Fitness, constraint checks, arrivals, variances, jumps, complete paths and run settings |

To search more candidates with a reproducible random seed:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --restarts 30 --attempts 168 --seed 123 --output results-long
```

The default is 8 restarts and 28 candidate walks per ship per restart. More search can improve the result but costs more time. Output is written only after finding a feasible solution; a failed search exits with an error. Choose a fresh output folder for each new run. Existing output artifacts are rejected unless explicitly resuming a warm-start checkpoint. Nothing is submitted to ESA automatically.

The included `results/` was generated with seed 42, 8 restarts and 28 attempts per ship. The original ESA evaluator independently accepted it and agreed with all four entries of the standalone evaluator's fitness vector:

| Check | Result |
| --- | --- |
| Objective (lower is better) | 431.51475976628717 |
| Invalid origins | 0 |
| Invalid paths | 0 |
| Arrival spread | 0.9993119239807129 (limit: 1) |
| Maximum jumps per ship | 299 (limit: 500) |
| Recorded runtime | About 62 seconds on the development machine |

The automated tests include solver behavior, official evaluator comparisons, warm-start safety, interruption recovery and CLI resumption. Both saved submission formats were also validated with third-party packages disabled (`python -S`).

## Continue optimizing an existing solution

Install the validation dependencies, then load the existing feasible chromosome:

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-validation.txt
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.matplotlib-cache'
.venv/Scripts/python.exe wormhole_solver.py --initial-solution results/solution.npy --max-runtime 600 --checkpoint-interval 30 --output results-warm
```

Warm-start reconstructs the loaded routes and retains their fleet as its incumbent. It first tries local route improvements within the arrival interval permitted by the other ships, then proposes randomized short segment reconnections with a bounded beam. It considers ships in descending variance order over repeated passes and checks the complete fleet before accepting a move. It does not invoke the original from-scratch constructor. On minimax plateaus it can improve secondary ship costs while keeping the primary objective unchanged.

The loaded solution, every accepted candidate, and the final solution are checked with the supplied official ESA evaluator. An invalid or malformed input fails before creating a checkpoint or exporting a solution. Every exported incumbent is feasible and has an official objective no greater than the solution loaded for that invocation. The original input file and the repository's `results/` files are protected, including file aliases. To start from a previous NPY while keeping it intact, choose a different, fresh output directory.

`--max-runtime` is the **optimization budget in seconds**; warm-start defaults to 60 seconds. Database loading, graph construction, initial ESA validation and final ESA validation/export are additional work. The official NetworkX graph is loaded once per invocation and can take substantial time and memory on this two-million-edge instance. Search uses cooperative deadline checks and may finish a short validation or filesystem operation after its deadline. A budget of zero validates and checkpoints the loaded solution without editing routes. The original multistart mode also accepts the limit and returns its best complete feasible fleet; if none has been found, it exits without a solution. `--restarts` and `--attempts` configure the original multistart mode only.

## Checkpoints and interrupted runs

Warm runs save `checkpoint.json`, `solution.npy`, `submission.json` and `report.json` before editing routes, on accepted improvements, at `--checkpoint-interval` seconds (default 30), and on normal completion. A checkpoint contains the best chromosome, random generator state, completed iteration count, cumulative search time, original baseline score, protected input path, and database/evaluator SHA-256 hashes. Reports include `initial_score`, the current invocation's `loaded_score`, `official_fitness`, `official_validated`, `iterations`, `elapsed_search_seconds` and `interrupted`.

Resume the checkpoint with a fresh runtime budget:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results-warm/checkpoint.json --max-runtime 600
```

Resume defaults to the checkpoint's directory and restores its seed, random stream and iteration position; `--seed` does not reset a resumed run. Database/evaluator hash mismatches are rejected. Resuming an older checkpoint cannot overwrite a better existing exported solution; load that better NPY into a fresh output directory instead. Use the same Python, dependency and solver versions for reproducible trial sequences. `--initial-solution` and `--resume` are mutually exclusive: loading a NPY starts a new search stream, while a checkpoint continues the saved stream.

Press **Ctrl+C during optimization** to stop, officially validate the best incumbent, and save it (exit code 130). After a hard termination, resume the last committed checkpoint. A partial proposal without an accepted incumbent is discarded and retried from its saved random state. Accepted incumbents are immediately checkpointed; a hard termination may lose work since the last completed checkpoint.

Files are written through flushed temporary siblings and atomic replacement. `checkpoint.json` is committed first and is the authoritative recovery record: if termination occurs between the other exports, resume reconstructs them from that checkpoint. The four output files are not a single filesystem transaction. An OS lock prevents two optimizers from writing the same directory and is released automatically when a process dies; the small `.optimizer.lock` file can remain on disk. Resume can use a fresh `--output` directory if desired.

The official evaluator dependencies are mandatory for warm-start; validation is never silently skipped. The standalone evaluator also reproduces float32 window subtraction, including nonrepresentable values such as 0.6. See `OPTIMIZATION_PLAN.md` for the original analysis, baseline and remaining search limitations. These heuristics cannot guarantee that a given runtime budget produces an improvement.

The development verification run passed **35 automated tests** with the official dependencies installed. On the full database, an 8-second warm search followed by a 5-second checkpoint resume improved the baseline objective from **431.51475976628717** to **431.036939007754**. The original baseline hashes remained unchanged, and the original solver ran with packages disabled (`python -S`), reproducing its first-restart score **437.71054453827674**. The improved, independently ESA-validated result is retained in `results-warm-verified/`:

```powershell
.venv/Scripts/python.exe wormhole_solver.py --resume results-warm-verified/checkpoint.json --max-runtime 600
```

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
