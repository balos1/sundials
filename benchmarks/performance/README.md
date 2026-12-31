# Performance Regression Gate and Suite Tooling

All scripts in this directory use Python 3.9+ standard library only. Unit tests
run automatically under CTest (`test_benchmark_performance_tools`) when
`BUILD_TESTING=ON`.

## How This Pairs With Other Tools

- **Tier 1 (`google/benchmark`)**: handles warmup, iteration calibration,
  `DoNotOptimize`, GPU stream-event / MPI max-rank manual timing, bandwidth
  reporting, and JSON output.
- **Tier 2/3 (Caliper + Adiak -> Spot + Thicket)**: captures solver-phase
  profiles on `arkstep`, `diffusion_2D`, `advection_reaction_3D`, and examples
  without disturbing tight microbenchmark loops.
- **Local / PR gate (this directory)**: adds what `google/benchmark`'s built-in
  `compare.py` omits — interleaved `AB`/`BA` paired bootstrap gating,
  cross-build `check=` validation, `ptxas`/ISA/instruction-count signals, and
  compile-cost tracking.
- **Cluster runners (future)**: Ramble or ReFrame can orchestrate both
  `google/benchmark` binaries and Caliper-instrumented MPI/GPU runs.

## Tools

### `compare.py`

Accepts Google Benchmark JSON (`--benchmark_format=json`, requiring exactly
one benchmark entry and converting `real_time` via `time_unit`), the single-line
legacy format (`seconds=<val> [check=<token>]`), or arbitrary example stdout via
`--example-mode` (wall-clock timing with optional `--time-regex` and
`--check-regex`). Runs interleaved `AB`/`BA` pairs, validates matching `check=`
labels/tokens, and gates the 95% paired bootstrap CI of the median slowdown
against `1.01`:

```bash
python3 benchmarks/performance/compare.py \
  --baseline "./harness-base/nvector_serial_bench --benchmark_filter=^BM_DotProd/1000$ --benchmark_format=json" \
  --candidate "./harness-cand/nvector_serial_bench --benchmark_filter=^BM_DotProd/1000$ --benchmark_format=json" \
  --pairs 30 --seed 0 --reps 10000 > report.json

python3 benchmarks/performance/compare.py --archive report.json
```

Exit codes: `0` pass (95% CI upper bound <= 1.01), `1` fail (95% CI lower
bound > 1.01), `2` invalid input or check mismatch, `3` inconclusive (95% CI
straddles 1.01).

### `signals.py`

Pre-timing screening signals:

- **`isa`**: compares `cuobjdump --dump-sass` (`cuda`) or
  `llvm-objdump -d -z -r` (`amdgpu`) disassembly (or pre-dumped text with
  `--prepared`).
- **`cpu`**: compares Linux `perf stat` user-space retired instructions
  (`instructions:u`, including hybrid PMU event names) and triggers full timing
  if candidate instruction count grows by more than 1%.
- **`ptxas`**: parses captured `nvcc --ptxas-options=-v` logs and checks
  `--max-lmem`, `--max-spill`, or baseline comparisons:

```bash
python3 benchmarks/performance/signals.py isa cuda base.so cand.so
python3 benchmarks/performance/signals.py ptxas build.log --kernel bench_atimes_kernel --max-lmem 0 --max-spill 0
```

### `build_metrics.py`

Measures clean CMake target compile time, peak subprocess RSS (normalized to
MiB on macOS and Linux), and built artifact sizes (`.so*`, `.dylib`,
`.*.dylib`, `.dll`, `.a`, `.lib`), then compares two JSON reports:

```bash
python3 benchmarks/performance/build_metrics.py measure \
  --build-dir build \
  --targets sundials_nvecserial_shared sundials_sunmatrixdense_shared \
  --jobs 4 \
  --clean-targets \
  --output build_base.json

python3 benchmarks/performance/build_metrics.py compare \
  --baseline build_base.json \
  --candidate build_cand.json \
  --max-time-ratio 1.15 \
  --max-size-ratio 1.10 \
  --max-rss-ratio 1.25 \
  --output-md build_diff.md
```

### `run_suite.py` and `suites.json`

`suites.json` defines a top-level `executables` table (`intree_path`,
`kind`: `"gbench"` | `"legacy"` | `"example"`, optional `mpi: true`) plus
named profiles: `smoke`, `micro-cpu`, `micro-gpu`, `micro-mpi`, `e2e-cpu`,
`e2e-mpi`, `e2e-gpu`, `pr-signals`, and `full`. Cases may specify per-case
`mpi_ranks`, `time_regex`, and `check_regex`; `"example"` cases run inside an
isolated temporary working directory so output files never pollute the repo.

Key flags:

- `--mode {smoke,compare,signals}`
- `--manifest PATH` (default: `benchmarks/performance/suites.json`)
- `--profile NAME` (default: `smoke`)
- `--filter REGEX` (matches case `id` or executable name)
- `--build-dir DIR` (for `smoke`)
- `--baseline-dir DIR` and `--candidate-dir DIR` (for `compare` and `signals`)
- `--pairs N` (even integer >= 30), `--seed N`, `--reps N`
- `--min-time STR` (optional `--benchmark_min_time` passed to non-MPI Google
  Benchmark cases; `smoke` automatically passes `1x`)
- `--mpiexec CMD`, `--mpi-ranks N`, `--mpi-args STR`
- `--output-json PATH`, `--output-md PATH`

## Standalone CMake Build

`benchmarks/performance/CMakeLists.txt` delegates to
`benchmarks/common/BenchTargets.cmake`, sharing identical target definitions
with in-tree builds:

```bash
cmake -S benchmarks/performance -B harness \
  -DCMAKE_BUILD_TYPE=Release \
  -DSUNDIALS_DIR=/path/to/install/lib/cmake/sundials \
  -DSUNDIALS_BENCH_ALIGN_FLAGS=ON
cmake --build harness -j
```

Pass `-Dbenchmark_DIR=/path/to/lib/cmake/benchmark`,
`-DSUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR=/path/to/gbench-src`, or
`-DSUNDIALS_BENCHMARKS_GBENCH_URL=/path/to/v1.9.4.tar.gz` for offline builds.

## Unit Tests and Linting

```bash
python3 -m unittest discover -s benchmarks/performance -p 'test_*.py'
ruff check benchmarks/performance
```
