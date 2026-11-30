#!/bin/bash
# Larger-N sweep (up to ~1M atoms). Uses binaries built against a copy of
# hmd.h with raised NMAX/NEMAX/NCLMAX (allocation caps only -- per-step
# copies are sized to actual n+nb, so timings stay comparable).
# xlarge is re-run as an overlap check against the standard build.
# Run from the repo root:  sbatch benchmarks/sweep/run_sweep_big.sl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:29:59
#SBATCH --output=benchmarks/sweep/sweep_big.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
module load openmpi

mkdir -p build_big/include
sed -e 's/#define NMAX 100000/#define NMAX 600000/' \
    -e 's/#define NEMAX 200000/#define NEMAX 1200000/' \
    -e 's/#define NCLMAX 100000/#define NCLMAX 600000/' include/hmd.h > build_big/include/hmd.h
grep -E "define (NMAX|NEMAX|NCLMAX)" build_big/include/hmd.h
nvcc -O3 -Ibuild_big/include -ccbin mpicxx -Xcompiler -fopenmp -o build_big/hmd_gpu   src/hmd_gpu.cu   -lm || exit 1
nvcc -O3 -Ibuild_big/include -ccbin mpicxx -Xcompiler -fopenmp -o build_big/hmd_graph src/hmd_graph.cu -lm || exit 1

cp pmd.in pmd.in.bak
for size in ${SIZES:-xlarge xxlarge huge mega}; do
  echo "##### size=$size #####"
  cp benchmarks/sweep/$size/pmd.in pmd.in
  echo "--- hmd_gpu (Phase 2, naive) ---"
  mpirun -n 2 ./build_big/hmd_gpu
  echo "--- hmd_graph (Phase 3, CUDA Graph) ---"
  mpirun -n 2 ./build_big/hmd_graph
done
mv pmd.in.bak pmd.in
echo "##### sweep done #####"
