# hmd-cuda-graph

**CSCI 596 (Scientific Computing and Visualization) Final Project — Programming track**

Triple-decker **MPI + OpenMP + CUDA** molecular dynamics, extending the hybrid
MPI+OpenMP `hmd.c` from Assignment 5 by porting the force-computation kernel,
`compute_accel()`, to the GPU — and then optimizing the per-timestep kernel
sequence with **CUDA Graphs** to eliminate repeated launch overhead.

## Goal

`compute_accel()` is called once per MD timestep. On the GPU, each call is a
short sequence of CUDA operations per thread (copies in, the force kernel,
copies out), and for modest system sizes each operation can take about as
long as the CPU-side cost of issuing it. Across the hundreds of thousands of
timesteps a typical MD run takes, that overhead adds up and the GPU sits idle
waiting on the CPU to issue the next operation.

![Two timelines on the same time axis. Left, today (eager): each CPU launch (orange) is followed by one short burst of GPU work (green), and the GPU is idle (gray) in between. Right, ideal: one CPU launch is followed by all GPU work back to back, finishing much earlier; the gap is marked time saved](benchmarks/overhead_anatomy.png)

The idea: record that per-step sequence once as a **CUDA Graph** and replay
it with a single launch, instead of paying the issue cost for every
operation, every step.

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

Phase 3 captures the per-step sequence shown above once (`cudaStreamBeginCapture`
/ `cudaStreamEndCapture` / `cudaGraphInstantiate`) and replays it every
subsequent step (`cudaGraphLaunch`) instead of re-issuing each kernel launch.
At the code level:

![Animation, code view, 3 timesteps. Left, eager: a highlight steps through the 8 CUDA calls in compute_accel() line by line, and each line immediately runs its operation on the GPU; this repeats every step, reaching 24 GPU submissions. Right, CUDA Graph: on the first call, the highlight steps through cudaStreamBeginCapture and the 9 captured calls, each adding a dashed graph node that is recorded but not run; cudaStreamEndCapture and cudaGraphInstantiate then turn them into a cudaGraphExec; after that, each step highlights only cudaGraphLaunch and all 9 nodes run in order, reaching 3 GPU submissions and finishing first](benchmarks/eager_vs_graph_code.gif)

The same two modes on a timeline, over two MD timesteps:

![Animation, two MD timesteps: in eager mode the CPU issues 8 calls per step (16 total), each followed by its GPU copy, memset or kernel; in CUDA Graph mode the CPU issues 1 call per step (2 total) and the GPU runs the whole sequence back to back. Host work (MPI exchange, half-kicks) is the same length in both, so Graph finishes earlier by the saved issue time only. Schematic, not to scale](benchmarks/eager_vs_graph.gif)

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
- [x] **Benchmark** — naive-GPU vs Graph-optimized across 8 system sizes,
      864 to 1,048,576 atoms (jobs 14851311, 15131218, 15131294). See
      Results below — Graph's edge appears at *large* N, not small N.

## Results

![Combined results: left panel is a bar chart showing CPU at 6,859 ms, naive GPU at 2,215 ms, and GPU+CUDA Graph at 2,078 ms; right panel is a line chart across 8 system sizes (864 to 1,048,576 atoms) where naive GPU and CUDA Graph stay within about 3% up to 186k atoms, then Graph pulls ahead, reaching 11% faster at 1M atoms](benchmarks/results_at_a_glance.png)

All timings are `CPU & COMT`: `MPI_Wtime()` around the **whole** MD loop
(every `single_step()`: `atom_move`/`atom_copy` MPI exchange,
`compute_accel()`, half-kicks), not `compute_accel()` alone.

**Left — correctness and speedup** (job 14851306, `nglob=55,296`, `nproc=2`,
`nthrd=4`, `num_device=2`, 100 steps): all three binaries agree exactly on
total energy, every printed digit. The GPU is ~3.1-3.3x faster than the CPU;
CUDA Graph replay is a further ~6% over naive launches here.

**Right — benchmark sweep** (300 steps per size, same config). Energies match
between naive and Graph at every size:

| size | nglob | naive GPU | GPU+Graph | graph/naive |
|---|---|---|---|---|
| tiny | 864 | 2,886 ms | 2,882 ms | 1.00x |
| small | 4,000 | 4,884 ms | 4,947 ms | 0.99x |
| medium | 16,384 | 4,894 ms | 5,053 ms | 0.97x |
| large | 55,296 | 6,528 ms | 6,354 ms | 1.03x |
| xlarge | 131,072 | 6,519 ms | 6,522 ms | 1.00x |
| xxlarge | 186,624 | 6,765 ms | 6,743 ms | 1.00x |
| huge | 442,368 | 15,790 ms | 15,131 ms | 1.04x |
| mega | 1,048,576 | 29,520 ms | 26,544 ms | **1.11x** |

The three largest sizes use binaries built with raised `NMAX`/`NEMAX`/
`NCLMAX` (`benchmarks/sweep/run_sweep_big.sl`); these are allocation caps
only, and re-running xlarge with that build reproduced the standard build's
times within 0.5%.

**What the data says.** The hypothesis going in was that Graphs would win
at *small* N, where launch overhead is the largest share of each step. That
didn't happen: up to 186k atoms the two stay within ~3% with no consistent
winner, because the timed loop is dominated by work the graph does not
capture (the `atom_move`/`atom_copy` MPI exchange and the sequential host
merge), so removing ~8 API calls per thread per step is lost in the noise.
Instead Graph pulls ahead at large N: +4% at 442k atoms, +11% at 1M. A
likely (not yet verified) reason is a side effect of Phase 3's design
rather than launch overhead itself: Phase 2 issues blocking `cudaMemcpy`
calls on each GPU's legacy default stream, so the two OpenMP threads that
share a GPU serialize; Phase 3 gives each thread its own stream, letting one
thread's copies overlap the other's kernel. That overlap is worth more as
copies and kernels grow with N. Confirming it would take an Nsight Systems
timeline, or a Phase 2 variant using per-thread streams without a graph.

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
