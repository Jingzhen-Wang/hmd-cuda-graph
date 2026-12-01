CC      ?= mpicc
NVCC    ?= nvcc
CFLAGS  = -O -Iinclude -fopenmp
NVFLAGS = -O3 -Iinclude -ccbin mpicxx -Xcompiler -fopenmp

# Pure CUDA versions (src/cuda_only/): 1 MPI rank = 1 GPU, no OpenMP.
# hmd.h still has `#include <omp.h>`; the header ships with GCC, so this
# normally compiles without -fopenmp.  If your compiler cannot find omp.h,
# add `-Xcompiler -fopenmp` to NVFLAGS_CUDA (header compatibility only --
# the cuda_only code uses no OpenMP features).
# Extra defines go in CUDA_DEFS, e.g.
#   make cuda_graph CUDA_DEFS=-DFORCE_RECAPTURE_EVERY=7
NVFLAGS_CUDA = -O3 -Iinclude -ccbin mpicxx
CUDA_DEFS    ?=
CUDA_DEPS    = src/cuda_only/hmd_cuda_common.cuh include/hmd.h

.PHONY: all gpu graph cuda cuda_graph clean

all: hmd_cpu

hmd_cpu: src/hmd_cpu.c include/hmd.h
	$(CC) $(CFLAGS) -o hmd_cpu src/hmd_cpu.c -lm

gpu: src/hmd_gpu.cu include/hmd.h
	$(NVCC) $(NVFLAGS) -o hmd_gpu src/hmd_gpu.cu -lm

graph: src/hmd_graph.cu include/hmd.h
	$(NVCC) $(NVFLAGS) -o hmd_graph src/hmd_graph.cu -lm

cuda: src/cuda_only/hmd_cuda_eager.cu $(CUDA_DEPS)
	$(NVCC) $(NVFLAGS_CUDA) $(CUDA_DEFS) -o hmd_cuda_eager src/cuda_only/hmd_cuda_eager.cu -lm

cuda_graph: src/cuda_only/hmd_cuda_graph.cu $(CUDA_DEPS)
	$(NVCC) $(NVFLAGS_CUDA) $(CUDA_DEFS) -o hmd_cuda_graph src/cuda_only/hmd_cuda_graph.cu -lm

clean:
	rm -f hmd_cpu hmd_gpu hmd_graph hmd_cuda_eager hmd_cuda_graph *.o
