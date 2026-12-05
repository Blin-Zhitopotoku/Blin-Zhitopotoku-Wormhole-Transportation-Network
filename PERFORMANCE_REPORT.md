# Optimizer performance study

The optimizer now expands route labels with NumPy, evaluates fleet changes incrementally and supports independent optimization workers. The mathematical search rules and acceptance criterion are unchanged. The default remains one worker; higher throughput does not guarantee a better final minimax score.

## What the profile found

The input for this study is `results-lns-best/solution.npy`, with official objective **393.8633483630838**. The database has 10,000 nodes and 1,998,600 directed edges. All experiments use the default retained LNS operators: local repair and segments of 5, 10 and 20 edges.

An instrumented 300-trial run with seed 42 showed these costs:

| Measurement | Before | Optimized |
| --- | ---: | ---: |
| Total profiled search | 15.732 s | 2.982 s |
| Bidirectional beam expansion | 14.047 s | 1.824 s |
| Candidate fleet evaluation | Full evaluation and decoding for each candidate | 0.136 s for 59 incremental evaluations |
| Function calls | 29.68 million | 3.79 million |
| Generated / evaluated / accepted fleets | 63 / 59 / 16 | 63 / 59 / 16 |
| Final official objective | 386.21990381216165 | 386.21990381216165 |

Beam expansion accounted for **89%** of the original profiled time. It constructed Python lists for millions of labels that were discarded immediately. The optimized implementation filters adjacency batches, retains stable rank order, and constructs paths only for retained labels. Random draws stay in the original adjacency order. Python's exact `uniform(1, 1.1)` arithmetic is reproduced using the same `Random.random()` stream; subclasses retain their own `uniform()` implementation.

The reference evaluator also decoded 6,000 chromosome entries and retraced every ship for each fleet candidate. The incremental evaluator caches up to 64 ship traces, retraces changed routes, and rebuilds penalties at every affected node, including effects on unchanged ships. It resums edge contributions in route order, preserving float32 arrival/cost rounding and stable visit ties. It does not subtract floating-point deltas from accumulated totals. Noncanonical inputs use the reference encode/decode path. Every accepted single-worker move still receives a full reference evaluation and ESA validation.

Additional changes remove tiny adjacency-array slices, cache up to 256 route statistics and 64 arrivals per repair workspace, and retain the existing four-entry suffix cache keyed by reserved nodes. Caches are bounded, transient and unnecessary for checkpoint correctness. The standard-library backend delays path-list allocation without requiring NumPy.

CPU profiling pauses the memory sampler to avoid attributing sampler and thread activity to the optimizer. Its memory observations cover setup and the final sample. Active-search memory peaks come from the separate, unprofiled benchmark sampler. `benchmark-performance-before` was an initial instrumentation check and is not used for timing claims.

## Correctness and reproducibility

The objective remains `10000 * max(ship_variances)`, followed by descending sorted ship variances as a secondary acceptance criterion. Shared/repeated nodes retain their chronological visit multipliers, capped at `10^10`. Signed edge means, separate float32 route-arrival and visit-clock accumulation, allowed origins, directed edges, zero termination and jump limits keep their existing semantics.

Fixed-work experiments compare the reference and optimized implementations on three independent seeds, 300 complete trials each. They require identical chromosomes, RNG states, diagnostics, selections and adaptive operator statistics; only measured operator seconds are excluded. All three comparisons matched exactly. The final unprofiled run took **4.63–6.24 times less time** for the same work. Automated differential tests additionally compare 600 randomized fleets containing signed times, ties, invalid paths and repeated visits, plus explicit penalty-cap cases.

Independent workers use `multiprocessing` with the **spawn** start method on both Windows and Linux. Worker zero keeps the base seed; other seeds are derived from SHA-256 of the base seed and worker index. Explicit distinct seeds are also supported. Fixed trial counts reproduce streams; wall-clock runs can stop at different trial counts because of scheduling.

Workers use exact local fleet evaluation and full local checks before accepting moves. The coordinator recomputes and validates each received new incumbent with the unmodified ESA evaluator before putting it into an authoritative checkpoint. It validates every final worker incumbent, including non-winning ones, and validates the final exported champion again. Checkpoint reports are treated as cached data and recomputed on resume. No worker labels its provisional evaluation as official.

The initial verified export exists before worker startup. The coordinator keeps its champion even when individual workers lag it. Checkpoints preserve all streams, route histories and adaptive statistics. Interrupted partial trials retry from saved RNG state. Resume keeps the worker count and seeds; changing the portfolio requires a fresh run from its exported solution. Existing input/output protection and atomic replacement remain in effect.

## Graph and memory

The official NetworkX evaluator dominates memory and is instantiated **only in the coordinator**. Each worker maps the same immutable CSR file, containing 40,052,064 bytes (**38.20 MiB**), using `mmap.ACCESS_READ`. The database SHA-256, binary SHA-256, format version and byte order guard cache reuse. Graph arrays are not pickled or copied into each worker. NumPy views are built directly over these buffers. Workers have private search state, bounded caches and temporary label batches.

The first worker study exposed another large allocation: on this Windows installation, importing NumPy with the default BLAS settings reserved approximately **499 MiB** of private memory; limiting BLAS to one thread reduced this to **17 MiB**. These are private/committed measurements, not physical RSS. Elementwise expansion does not use BLAS. Spawned workers now receive one thread for OpenBLAS, OMP, MKL and related numerical libraries **before their imports**. The coordinator's environment is restored immediately after spawning. Tests verify the settings and restoration.

Memory is sampled every 0.1 seconds. Windows reports process-tree private bytes and RSS. Linux also reports proportional set size (PSS). Summed RSS counts shared graph pages more than once; Windows private bytes include committed reservations and should not be interpreted as physical resident usage. Per-process records retain sampled peaks. Very short transient allocations can fall between samples.

## Benchmark protocol and results

The initial study used seeds **0–4**, **30 seconds per arm**, and reference/optimized single-worker plus optimized two/four-worker arms, with arm order rotated between seeds. Its memory findings motivated native thread limits. A second study repeats all four arms with the final implementation, seeds **0–4**, and **20 seconds per arm**. Both start from the same 393.8633483630838 incumbent. Compare arms within a study, not scores across different budgets.

Each budget starts after input validation and, for a portfolio, after all workers reach a common startup barrier. Checkpointing and search-time coordinator validation count toward the budget. Final validation and process cleanup add a small overrun. Execution time includes per-arm startup and export; the shared database/ESA setup is reported separately and must be added when estimating a fresh CLI invocation. CPU time sums the coordinator and workers. More workers therefore receive more CPU work under an equal wall-clock budget.

Candidate throughput counts **complete fleet evaluations**, not individual edge labels or unsuccessful repair attempts. Feasible throughput excludes path/origin and arrival rejections. A feasible candidate need not improve the objective; acceptance and primary-improvement counters remain available separately.

Final implementation, five seeds, 20 seconds per arm; throughput and objectives are arithmetic means except the best-objective column:

| Arm | Evaluated fleets/s | Feasible fleets/s | Mean objective | Best objective |
| --- | ---: | ---: | ---: | ---: |
| Reference, 1 worker | 2.09 | 1.67 | 380.822028 | 377.116452 |
| Optimized, 1 worker | 8.95 | 7.16 | 357.146945 | 354.882087 |
| Optimized, 2 workers | 15.47 | 12.63 | 358.657939 | 354.882087 |
| Optimized, 4 workers | 29.79 | 24.46 | 361.409846 | 359.299762 |

The optimized single worker increased feasible evaluations per second by **4.28×**, beat the reference score on **5/5 seeds**, and reduced mean objective by **6.22%** relative to the equal-budget reference. Four workers evaluated feasible fleets **14.63×** faster than the reference but lost to the optimized single worker on **5/5 seeds**. Two workers lost four pairs and tied one against the optimized single worker. This supports retaining the default of one worker, rather than choosing a default from throughput alone.

| Arm | Mean execution seconds | Measured CPU seconds | Peak tree private MiB | Peak summed RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| Reference, 1 worker | 20.208 | 19.57 | 1382.2 | 913.9 |
| Optimized, 1 worker | 20.119 | 18.54 | 1382.2 | 913.9 |
| Optimized, 2 workers | 20.688 | 41.24 | 1457.5 | 1087.0 |
| Optimized, 4 workers | 21.273 | 74.99 | 1532.0 | 1259.8 |

Worker CPU timing starts at worker-function entry; interpreter bootstrap before entry is excluded. The per-arm execution measurements exclude the common **8.265-second** database/ESA setup. Final checks and process cleanup explain the larger execution-time overrun with more workers. The memory values are maxima across the five arms, not sums of unrelated per-process high-water marks.

For context, the initial 30-second study produced mean objectives **379.260063 / 350.116289 / 349.097218 / 351.030301** for reference one-worker and optimized one/two/four-worker arms respectively. Its feasible throughputs were **1.50 / 6.08 / 11.21 / 20.52** fleets/s. Two workers slightly improved the mean at that longer budget, while one worker found the best individual result. These five-seed samples do not establish a universally best portfolio size.

Before the thread limit, four workers peaked at **3462.4 MiB** of private memory. The final study peaked at **1532.0 MiB**, consistent with the isolated NumPy-import probe and removal of roughly 482 MiB of unused private reservations per worker. Process details confirm that no worker imported NetworkX. The physical-memory interpretation remains the RSS/PSS distinction described above.

The best feasible solution across both studies is **341.5934251552244**, from the 30-second optimized single-worker run with seed 1. It was reloaded and independently validated again into **`results-performance-best/`**, with fitness `[341.5934251552244, 0, 0, -4.655122756958008e-05]`. It improves the loaded 393.8633483630838 objective by **13.27%**. The original `results/`, `results-lns-best/` and all other preexisting solution artifacts remain unchanged; both benchmark preservation audits passed. The final benchmark's source hashes also match the delivered implementation.

The original raw results included source snapshots/hashes, package/platform versions, timing, memory, per-worker seeds, per-arm solutions and protection hashes. The compact repository summary remains in [`PERFORMANCE_RESULTS.json`](PERFORMANCE_RESULTS.json). During subsequent cleanup, raw benchmark outputs and profiles were removed, preserving the best solution in `results-performance-best/` and the winning adaptive checkpoint at `benchmark-performance-study/seed-01/optimized-w1/checkpoint.json`. The best NPY, report and checkpoints have Git ignore exceptions so they can accompany the project to Kaggle. Historical artifact paths in the summary record provenance and may no longer exist locally.

## Windows, Linux and Kaggle

Windows testing uses Python 3.13.5; Ubuntu/WSL testing uses Python 3.14.4. Both use NumPy 2.5.5, NetworkX 3.7, Matplotlib 3.11.2 and Loguru 0.8.0. The full 88-test suite passed on each OS, including real spawn workers, read-only mappings, official evaluator comparisons, deterministic resumption, lagging-worker protection, startup interruption and killed-coordinator recovery.

A complete-graph Ubuntu run with two workers, seed 42 and a five-second search budget reached **372.077736974461**, with zero invalid origins/paths and arrival residual **−0.0002576112747192383**. It evaluated 173 fleets, of which 160 were feasible. Sampled tree PSS peaked at approximately 1,010 MiB; each worker used approximately 24 MiB of private memory and never imported NetworkX. This is a portability check, not an equal-machine Windows/Linux speed comparison.

Kaggle hosting itself was not available for testing. The implementation uses portable Python spawn, read-only file mappings and NumPy rather than fork inheritance, Windows-only shared-memory names or notebook-defined worker functions. Launch the CLI script, keep its supporting modules alongside it, and supply writable `/kaggle/working` output/cache paths when the source dataset is read-only. See the README command example.

## Acceleration choices and remaining limits

NumPy is already required by the ESA evaluator. [Buffer views](https://numpy.org/doc/stable/reference/generated/numpy.frombuffer.html) and vectorized numerical filtering address the measured hotspot without compiler startup or a new required dependency. Stable selection and the original Python RNG stream are deliberate correctness requirements.

Numba was investigated as a possible next acceleration layer, but is **not enabled or claimed as a measured speedup**. Its Python/NumPy version matrix must match the runtime; see the [official installation and support table](https://numba.readthedocs.io/en/stable/user/installing.html). A compatible Numba runtime was not installed in the Windows environment, and the attempted package-resolution request could not reach PyPI from that environment. A JIT implementation would need separately validated float64 filtering, stable selection, RNG consumption and signed-time behavior, plus accounting for per-worker compilation and LLVM memory. The measured NumPy implementation is the supported path; Numba remains an optional future experiment.

The main remaining search costs are numerical label filtering/selection and mandatory verification of accepted moves. Whole-route Dijkstra is not a dominant default-operator cost. Further work should first measure coordinator validation saturation and potential compiled numerical kernels, then benchmark them with exact trajectories and real setup costs. Sharing incumbents between workers could improve portfolio quality, but changes the search algorithm and fixed-stream reproducibility; it is intentionally outside this performance change.

The worker count remains a workload-dependent choice. Independent portfolios can explore more feasible candidates yet lose to a single stream's final score. Short budgets, CPU quotas, graph-cache I/O and the coordinator's mandatory ESA graph can dominate end-to-end execution. No globally optimal score or universal worker speedup is claimed.

Python's [multiprocessing documentation](https://docs.python.org/3/library/multiprocessing.html) explains spawn/import requirements; [mmap documentation](https://docs.python.org/3/library/mmap.html) documents portable read-only file mapping.
