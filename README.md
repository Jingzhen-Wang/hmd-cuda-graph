# hmd-cuda-graph

**CSCI 596 (Scientific Computing and Visualization) Final Project — Programming track**

Triple-decker **MPI + OpenMP + CUDA** molecular dynamics, extending the hybrid
MPI+OpenMP `hmd.c` from Assignment 5 by porting the force-computation kernel,
`compute_accel()`, to the GPU — and then optimizing the per-timestep kernel
sequence with **CUDA Graphs** to eliminate repeated launch overhead.

## Goal

`compute_accel()` is called twice per MD timestep. For modest system sizes,
each of the handful of kernels involved (build cell list, pair-force kernel,
half-kicks, …) runs in only a few microseconds on the GPU — comparable to or
smaller than the CPU-side launch overhead of `cudaLaunchKernel`. Across the
hundreds of thousands of timesteps a typical MD run takes, that overhead adds
up and the GPU sits idle waiting on the CPU to issue the next kernel.

![Timeline: CPU issuing repeated cudaLaunchKernel calls (orange) while the GPU is mostly idle (gray) between short bursts of actual kernel work (green)](benchmarks/overhead_anatomy.png)

This project ports the force kernel to CUDA, confirms correctness against the
CPU reference, then captures the fixed per-step kernel sequence into a
**CUDA Graph** and replays it instead of re-issuing individual launches —
benchmarking the launch-overhead-bound regime (small systems) against the
compute-bound regime (large systems) to show where Graphs pay off.

## Architecture (3 layers, same spatial decomposition as `hmd.c`)

```
MPI (inter-node, domain decomposition)        -- unchanged from hmd.c
 └─ OpenMP (one thread per GPU on the node)    -- unchanged pattern from pi3.cu
     └─ CUDA (per-thread cell-block force kernel, on its own cudaSetDevice)
```

![Architecture, eager vs. CUDA Graph: both share the same MPI rank x2, OpenMP x4 per rank, GPU x2 per node stack. In eager mode (Phase 2) each CPU thread makes 8 separate calls to its GPU every step (3 host-to-device copies, 2 memsets, the kernel, 2 device-to-host copies). In CUDA Graph mode (Phase 3) the same operations plus a copy of n are captured once into a graph, and each step is a single cudaGraphLaunch call](benchmarks/architecture.png)

- **MPI layer**: unchanged from `hmd.c` — `atom_copy()` / `atom_move()` still
  run on the host, exchanging boundary atoms between ranks.
- **OpenMP layer**: each MPI rank spawns `NUM_DEVICE` threads; each thread
  owns one GPU (`cudaSetDevice(mpid % NUM_DEVICE)`) and the sub-block of
  linked-list cells that thread owned in `hmd.c`'s CPU version.
- **CUDA layer**: the pair-force double loop over a cell block, ported from
  `compute_accel()`'s inner loop (same linked-cell / minimum-image logic as
  `pdf.cu`'s GPU histogram kernel).

![Timeline comparison: eager mode repeats CPU-launch-then-GPU-kernel for each of several kernels per step, while CUDA Graph issues one launch and the GPU runs all kernels back to back, saving the repeated launch overhead](benchmarks/eager_vs_graph.png)

Phase 3 captures this whole per-step kernel sequence once (`cudaStreamBeginCapture`
/ `cudaStreamEndCapture` / `cudaGraphInstantiate`) and replays it every
subsequent step (`cudaGraphLaunch`) instead of re-issuing each kernel launch.

## Plan / milestones

- [x] **Phase 0** — repo skeleton, CPU baseline (`hmd_cpu.c`, copied from
      Assignment 5) builds and runs as a correctness reference.
- [x] **Phase 1** — single-GPU, single-MPI-rank CUDA port of
      `compute_accel()` (`src/hmd_gpu.cu`). Validated on CARC (`gpu` partition,
      job 13733768): total energy matches the CPU reference exactly to every
      printed digit across all 10 timesteps, and the GPU kernel runs ~9.5x
      faster on compute time (0.68s vs 6.51s for `CPU & COMT`).
- [x] **Phase 2** — wrap into the full MPI + OpenMP(1 thread/GPU) + CUDA
      structure, matching `pi3.cu`'s multi-GPU pattern. **Validated** on
      CARC (job 14851306, `nproc=2`, `nthrd=4`, `num_device=2`): total
      energy matches the CPU reference exactly to every printed digit
      across all 10 timesteps; ~3.1x faster compute time than CPU
      (2.21s vs 6.86s for `CPU & COMT`). (First attempt, job 13770832,
      failed with `MPI_ERR_RANK` — root-caused to a test-script bug,
      `mpirun -n 1` against a binary compiled for `nproc=2`, not a code
      bug; fixed by launching `-n 2`.)
- [x] **Phase 3** — capture the per-step kernel sequence as a CUDA Graph
      (`cudaGraphExec`), replayed instead of re-launched each step.
      Implemented (`src/hmd_graph.cu`), with captured device buffers
      sized to actual need + 25% headroom rather than the compile-time
      maxima, so per-step bandwidth isn't inflated at small system sizes.
      **Validated** alongside Phase 2 (job 14851306): energy again
      matches to every printed digit. Compute time was 2.08s — now
      ~6% *faster* than Phase 2's naive launches (2.21s) on this test
      case (55,296 atoms, 100 steps), after the buffer-sizing fix
      removed the unfair per-step bandwidth tax the first implementation
      paid regardless of system size.
- [x] **Benchmark** — launch-overhead-bound (small N) vs compute-bound
      (large N) comparison, naive-GPU vs Graph-optimized, plotted (job
      14851311). See Results below — the real sweep does **not** show a
      clean small-N-favors-Graph crossover.

## Results so far

![Combined results: left panel is a bar chart showing CPU at 6,859 ms, naive GPU at 2,215 ms, and GPU+CUDA Graph at 2,078 ms; right panel is a line chart across 5 system sizes (864 to 131,072 atoms) showing naive GPU and CUDA Graph staying within about 3% of each other throughout, no large crossover](benchmarks/results_at_a_glance.png)

All timings are `CPU & COMT`: `MPI_Wtime()` around the **whole** MD loop
(every `single_step()`: `atom_move`/`atom_copy` MPI exchange,
`compute_accel()`, half-kicks), not `compute_accel()` alone.

All three binaries agree exactly on total energy (every printed digit, all
printed steps) on the same validation job (14851306, `nglob=55,296`,
`nproc=2`, `nthrd=4`, `num_device=2`, 100 steps):

![Bar chart: MD loop wall time for CPU (6,859 ms), naive GPU / Phase 2 (2,215 ms), and GPU + CUDA Graph / Phase 3 (2,078 ms), same job and node](benchmarks/timing_comparison.png)

The GPU is ~3.1-3.3x faster than the CPU either way; at this system size,
CUDA Graph replay is now also a modest win over naive per-step launches
(~6% faster), after fixing Phase 3's captured-buffer sizes to track actual
need instead of the compile-time maxima.

### Benchmark sweep: does Graph's advantage grow at small N?

The hypothesis going in was that Graphs should pull further ahead at *small*
N (launch-overhead-bound) and fall behind at *large* N (compute-bound). We
swept 5 system sizes (864 -> 131,072 atoms, 300 steps each, same `nproc=2`
/ `nthrd=4` / `num_device=2` config) on CARC (jobs 14851311, 15131218):

![Line chart: naive GPU vs. CUDA Graph MD loop wall time across 5 system sizes (864 to 131,072 atoms), both lines close together throughout, no large gap in either direction](benchmarks/sweep_timing.png)

| size | nglob | naive GPU | GPU+Graph | graph/naive |
|---|---|---|---|---|
| tiny | 864 | 2,886 ms | 2,882 ms | 1.00x (tie) |
| small | 4,000 | 4,884 ms | 4,947 ms | 0.99x (Graph 1.3% slower) |
| medium | 16,384 | 4,894 ms | 5,053 ms | 0.97x (Graph 3.1% slower) |
| large | 55,296 | 6,528 ms | 6,354 ms | 1.03x (Graph 2.7% faster) |
| xlarge | 131,072 | 6,519 ms | 6,522 ms | 1.00x (tie) |

A larger run (186k / 442k / 1.05M atoms, `benchmarks/sweep/run_sweep_big.sl`)
is in progress on CARC.

**The data doesn't show the clean crossover we expected** — differences are
small (within ~3%) and non-monotonic across sizes, not a widening Graph
advantage toward small N. The likely reason: CUDA Graph capture/replay only
eliminates the *kernel-launch* overhead inside `compute_accel()`. Every step
still pays for work the graph does **not** capture — the host-side
`atom_copy()`/`atom_move()` MPI boundary exchange, and the sequential
per-thread merge loop after the parallel region — and at every size tested
here, that uncaptured per-step cost is large enough to dominate whatever
launch overhead Graphs remove. In other words: Graphs helped (Phase 2 vs.
Phase 3 above), but the benefit is capped by how much of the timestep is
actually inside the captured region, not by system size alone. A sweep to
much smaller N (fewer atoms per GPU, so even less kernel work relative to
the fixed MPI/merge cost) or capturing more of the timestep in the graph
would be needed to see a stronger effect.

## Build

```
make            # builds the CPU reference binary, hmd_cpu
make gpu        # (Phase 1+) builds the CUDA binary, hmd_gpu
make graph      # (Phase 3) builds the CUDA-Graph binary, hmd_graph
```

## Layout

```
include/hmd.h        Shared header (from Assignment 5)
src/hmd_cpu.c         CPU reference (= Assignment 5's hmd.c, for validation)
src/hmd_gpu.cu         CUDA port of compute_accel()            [Phase 1]
src/hmd_graph.cu          + CUDA Graph optimization             [Phase 3]
scripts/               Slurm scripts for CARC Discovery
benchmarks/            Timing data & plots
pmd.in                 MD run parameters (from Assignment 5)
```

## Status

All phases complete: Phases 0-3 implemented and validated (exact energy
match, CPU vs. naive GPU vs. GPU+CUDA Graph), and the benchmark sweep run
and analyzed (see Results above).
