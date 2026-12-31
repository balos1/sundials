# SUNDIALS Benchmarks

This directory contains SUNDIALS performance benchmarks using a layered
architecture:

- **Tier 1 microbenchmarks (`google/benchmark`)**: single-node CPU, OpenMP,
  small MPI, CUDA, HIP, and SYCL kernel sweeps across `N_Vector`, `SUNMatrix`,
  `SUNLinearSolver`, `SUNNonlinearSolver`, and `SUNDomEigEstimator` (zero
  Caliper inner-loop overhead).
- **Tier 2/3 end-to-end & multi-node PDE benchmarks**: `arkstep_benchmark`,
  32 repurposed `bench_ex_*` package examples (covering all 6 native
  integrator/nonlinear solver packages and all 7 ARKODE steppers),
  `diffusion_2D/`, and `advection_reaction_3D/` (ready to pair with
  Caliper + Adiak -> Spot + Thicket and Ramble or ReFrame for CPT scaling).
- **Fast local / PR gating (`performance/`)**: interleaved `AB`/`BA` paired
  bootstrap gating (`compare.py`), deterministic pre-timing checks
  (`signals.py`), build-cost tracking (`build_metrics.py`), and suite runner
  (`run_suite.py`).

## Layout

- `common/`:
  - `bench_common.h`: C99/C++17 measurement helpers (strict parsing,
    monotonic wall clock, legacy output formatting).
  - `bench_gbench.hpp`: RAII `SUNContext`, checksum label helpers, MPI rank-0
    reporter, and max-rank manual timing.
  - `bench_gpu.hpp`: shared CUDA/HIP/SYCL stream, event/host-timer, and
    `N_Vector` execution-policy abstraction.
  - `BenchFindGBench.cmake`: finds `benchmark::benchmark` or builds
    `google/benchmark` v1.9.4 in an isolated sub-build (avoiding collision with
    SUNDIALS' `benchmark` custom target; offline-overridable with
    `benchmark_DIR`, `SUNDIALS_BENCHMARKS_GBENCH_SOURCE_DIR`, or
    `SUNDIALS_BENCHMARKS_GBENCH_URL`).
  - `BenchTargets.cmake`: single target-definition file shared by both in-tree
    and standalone builds.
  - `BenchExampleTargets.cmake`: defines the 32 `bench_ex_*` executables across
    all 6 native packages (`ARKODE`, `CVODE`, `CVODES`, `IDA`, `IDAS`,
    `KINSOL`) and all 7 ARKODE steppers (`ARKStep`, `ERKStep`, `MRIStep`,
    `LSRKStep`, `SPRKStep`, `SplittingStep`, `ForcingStep`), plus
    time-dependent mass matrix, `SUNAdaptController`, and standalone `ERKStep`
    relaxation coverage.
- `nvector/`: unified `nvector_bench.cpp` (+ CUDA/HIP/SYCL wrappers) building
  `nvector_<backend>_bench` across `serial`, `senswrapper`, `manyvector`,
  `openmp`, `parallel`, `mpimanyvector`, `mpiplusx`, `cuda`, `hip`, and `sycl`.
  Legacy `test_nvector_performance` targets remain intact.
- `sunmatrix/`: `sunmatrix_bench.cpp` (`dense`, `band`, `csr`, `csc`).
- `sunlinsol/`: `bench_krylov_common.hpp`, `sunlinsol_bench.cpp` (CPU direct,
  Krylov, preconditioned Krylov, and restarted GMRES),
  `sunlinsol_krylov_mpi_bench.cpp` (MPI halo-exchange Krylov), and
  `sunlinsol_krylov_gpu_bench.hpp` (+ CUDA/HIP/SYCL wrappers).
- `sunnonlinsol/`: `sunnonlinsol_bench.cpp` (`newton`, Anderson-accelerated
  `fixedpoint`, `auto`, and `NewtonSens` with `N_Vector_SensWrapper`).
- `sundomeigest/`: `sundomeigest_bench.cpp` (`power`, and `arnoldi` when
  LAPACK is enabled).
- `arkstep/`: pure C99 end-to-end `arkstep_benchmark.c`.
- `performance/`: standalone CMake wrapper (`CMakeLists.txt`), compact
  `suites.json`, `compare.py`, `signals.py`, `build_metrics.py`,
  `run_suite.py`, and unit tests.

## Quick Start (In-Tree Build)

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSUNDIALS_ENABLE_BENCHMARKS=ON \
  -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build -R 'bench|arkstep_benchmark' --output-on-failure
python3 benchmarks/performance/run_suite.py --mode smoke --build-dir build
```

All Tier 1 and `arkstep_benchmark` executables are built directly into
`<build>/benchmarks/`. Toggle modules with:

- `-DBENCHMARK_NVECTOR=ON|OFF` (existing option, default `ON`)
- `-DSUNDIALS_ENABLE_BENCHMARKS_SUNMATRIX=ON|OFF` (default `ON`)
- `-DSUNDIALS_ENABLE_BENCHMARKS_SUNLINSOL=ON|OFF` (default `ON`)
- `-DSUNDIALS_ENABLE_BENCHMARKS_SUNNONLINSOL=ON|OFF` (default `ON`)
- `-DSUNDIALS_ENABLE_BENCHMARKS_SUNDOMEIGEST=ON|OFF` (default `ON`)
- `-DSUNDIALS_ENABLE_BENCHMARKS_PACKAGES=ON|OFF` (default `ON`)
- `-DSUNDIALS_BENCHMARKS_GBENCH_URL=<url-or-archive>` (optional offline mirror)

## Quick Start (Standalone Cross-Branch Comparison)

```bash
cmake -S benchmarks/performance -B harness-base \
  -DCMAKE_BUILD_TYPE=Release \
  -DSUNDIALS_DIR=/path/to/install-base/lib/cmake/sundials
cmake --build harness-base -j

cmake -S benchmarks/performance -B harness-cand \
  -DCMAKE_BUILD_TYPE=Release \
  -DSUNDIALS_DIR=/path/to/install-cand/lib/cmake/sundials
cmake --build harness-cand -j

python3 benchmarks/performance/run_suite.py \
  --mode compare \
  --profile micro-cpu \
  --baseline-dir harness-base \
  --candidate-dir harness-cand \
  --pairs 30 \
  --output-json cmp.json \
  --output-md cmp.md
```

Pass `-DSUNDIALS_BENCH_ALIGN_FLAGS=ON` to add
`-falign-functions=64 -falign-loops=64` to C/C++ compilations on GCC/Clang
(automatically scoped away from `nvcc`).

## Running Tier 1 Benchmarks Directly

Every Tier 1 executable uses standard `google/benchmark` flags:

```bash
./build/benchmarks/nvector_serial_bench --benchmark_list_tests
./build/benchmarks/nvector_serial_bench --benchmark_filter='^BM_LinearSum/'
./build/benchmarks/sunlinsol_bench --benchmark_filter='^BM_Krylov_SpgmrCgs/' --benchmark_format=json
mpirun -n 2 ./build/benchmarks/nvector_parallel_bench --benchmark_filter='^BM_DotProdMulti/'
```

Each benchmark sets a `label` of `check=<checksum-or-token>` outside the timed
loop so `compare.py` verifies identical numerical output across builds.

See [performance/README.md](performance/README.md) for regression-gate details.
