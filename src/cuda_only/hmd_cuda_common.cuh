/*----------------------------------------------------------------------
hmd_cuda_common.cuh -- 纯 CUDA 版本（hmd_cuda_eager.cu / hmd_cuda_graph.cu）
共用的工具函数和 kernel。

必须在 hmd.h 之后 include：这里用到 hmd.h 中的常量 NEMAX / NMAX / EMPTY /
RCUT、MPI 进程号 sid，以及全局数组 r / ra / head / lscl。

内容一览：
  CK()                 CUDA 错误检查宏（出错时打印位置并 MPI_Abort）
  FREE_D() / FREE_H()  释放显存 / pinned 内存，并立即把指针置 NULL
  TPB                  每个 block 的线程数（threads per block）
  hmd_cap()            "需求量 + 25% + 64" 的容量计算，上限为编译期最大值
  warp_sum()           warp 内 shuffle 规约
  accel_per_atom       新的力 / 势能 kernel：一个线程负责一个 resident 原子
  hmd_stream           全程唯一的 CUDA stream（创建一次，运行期间永不销毁）
  hmd_cuda_init()      选卡 + 注册 pinned 内存 + 建 stream
  hmd_cuda_finalize()  同步 + 解除 pinned 注册
----------------------------------------------------------------------*/
#ifndef HMD_CUDA_COMMON_CUH
#define HMD_CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

/*======================================================================
  1. 错误检查
======================================================================*/

/* CK(call)：执行一次 CUDA runtime API 调用，检查返回值。
   失败时打印 rank、文件、行号、调用语句原文（#call）和错误名/错误描述，
   然后 MPI_Abort 结束所有 rank —— 只有一个 rank 出错时，用 exit() 会让其余
   rank 卡死在下一次 MPI 通信里。

   kernel launch（<<<...>>>）本身没有返回值，launch 配置错误（比如 grid 为 0、
   block 线程数超过上限）要靠紧随其后的 CK(cudaGetLastError()) 才能发现。
   kernel 执行期间的错误（比如越界访问）是异步的，会在之后第一个会同步的
   调用（cudaStreamSynchronize 等）的返回值里出现，同样会被 CK 捕获。 */
#define CK(call)                                                            \
  do {                                                                      \
    cudaError_t ck_err_ = (call);                                           \
    if (ck_err_ != cudaSuccess) {                                           \
      fprintf(stderr,                                                       \
              "[rank %d] CUDA error at %s:%d\n"                             \
              "  call : %s\n"                                               \
              "  error: %s (%s)\n",                                         \
              sid, __FILE__, __LINE__, #call,                               \
              cudaGetErrorName(ck_err_), cudaGetErrorString(ck_err_));      \
      fflush(stderr);                                                       \
      MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                       \
  } while (0)

/* 释放后立即置 NULL。原 hmd_graph.cu 的重新录制路径就是因为 free 后没有置
   NULL，"if (!dev_head) cudaMalloc(...)" 判断失效，导致 use-after-free。 */
#define FREE_D(p) do { if (p) { CK(cudaFree(p));     (p) = NULL; } } while (0)
#define FREE_H(p) do { if (p) { CK(cudaFreeHost(p)); (p) = NULL; } } while (0)

/*======================================================================
  2. 常量与小工具
======================================================================*/

/* 每个 block 的线程数。必须是 32（warp 大小）的整数倍，下面的 block 内规约
   依赖这一点。128 = 4 个 warp：寄存器用量适中，一个 SM 上能同时驻留多个
   block，方便 warp 调度器在访存等待时切换。 */
#ifndef TPB
#define TPB 128
#endif
#if (TPB % 32) != 0 || TPB > 1024
#error "TPB must be a multiple of 32 and at most 1024"
#endif
#define NWARP (TPB/32)

/* 缓冲区容量：需求量 + 25% 余量 + 64，不超过编译期上限 limit。
   eager 版用它减少重新分配的次数；graph 版用它让一份录制好的 graph
   能容纳 n / nb 在运行中的正常小幅波动，不必每步都重新录制。 */
static inline int hmd_cap(int need, int limit) {
  int c = need + need/4 + 64;
  return (c < limit) ? c : limit;
}

/*======================================================================
  3. 设备端：warp 规约 + 力 kernel
======================================================================*/

/* warp 内求和：每轮把 offset 之外 lane 的值加到自己身上，
   offset = 16, 8, 4, 2, 1，5 轮后 lane 0 持有 32 个值的总和。
   __shfl_down_sync 直接读取同一 warp 内另一个线程的寄存器，不经过 shared
   memory。第一个参数 0xffffffff 是参与掩码，表示 32 个 lane 全部参与 ——
   所以调用时整个 warp 的 32 个线程都必须执行到这里（见 kernel 中"不能
   early return"的说明）。 */
__device__ __forceinline__ double warp_sum(double v) {
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

/*----------------------------------------------------------------------
accel_per_atom：计算 resident 原子的加速度 ra[0:n-1] 以及势能的 block 部分和。

【线程映射】
  一个线程负责一个 resident 原子 i = blockIdx.x*TPB + threadIdx.x。
  原实现是"一个 block 一个 cell、每个 block 只有 1 个线程"（<<<grid,1>>>），
  每个 warp 只有 1/32 的 lane 在干活；现在每个 warp 的 32 个 lane 各自负责
  一个原子，硬件利用率高得多。

【为什么不需要 atomic】
  不使用牛顿第三定律：线程 i 只累加作用在 i 上的力，只写 ra[3*i..3*i+2]。
  每个输出地址只有一个线程写，线程之间没有写冲突，所以不需要 atomicAdd。
  代价是每个原子对 (i,j) 会被算两次（i 的线程算一次，j 的线程算一次），
  这一点与 hmd_cpu.c 的 OpenMP 版本一致。
  势能同样先在线程自己的寄存器里累加，再通过 warp shuffle + shared memory
  做确定性的树形规约，最后每个 block 只写一个 pe_block[blockIdx.x]，
  也不需要 atomic；而且规约顺序固定，每次运行结果逐位相同。

【为什么在寄存器里累加】
  原 kernel 在最内层循环里直接对全局内存做 ra[3*ii+a] += ...，每次都是一次
  全局内存读 + 一次全局内存写。现在 ax/ay/az/pe_i 都是局部变量（放在寄存器
  里），循环结束后对 ra 只写一次。

【累加顺序与逐位一致】
  对固定的 i，邻居 cell 按 d0、d1、d2 从 -1 到 1 的顺序遍历，每个 cell 内按
  链表顺序遍历 j —— 与原 kernel 和 hmd_cpu.c 中原子 i 看到的 j 序列完全相同。
  每一步的浮点表达式也与原 kernel 逐字相同，所以力与原实现逐位相同。
  （注：nvcc 默认 --fmad=true，会把 a*b+c 融合成 FMA，与没有 FMA 的 CPU 结果
  可能在最后一位不同；原 GPU 实现同样如此。若想与 CPU 逐位比较，可以加
  -fmad=false 编译。）
  势能的规约顺序与原实现（按 cell 累加、host 端按 cell 求和）不同，
  因此势能的最后一位可能不同。

【__restrict__ 的作用】
  告诉编译器这些指针指向的内存互不重叠（比如写 ra 不会改变 r 的内容）。
  编译器因此可以放心地把 r / head / lscl 的读取保留在寄存器里、重排加载
  顺序，并对只读数据使用只读数据缓存（LDG）。不加 __restrict__ 时，编译器
  必须假设每次写 ra 之后 r 可能已被修改，只能重新读取。

【__launch_bounds__(TPB)】
  告诉编译器这个 kernel 每个 block 最多 TPB 个线程，编译器据此分配寄存器，
  保证 TPB 个线程的 block 一定能启动。

【参数】
  r        [cap_ne*3]  resident + halo 原子坐标（x0 y0 z0 x1 ...）
  ra       [cap*3]     输出：加速度；n <= i < cap 的位置写 0
  head     [lcxyz2]    每个 cell 链表的第一个原子
  lscl     [cap_ne]    链表中的下一个原子
  pe_block [gridDim.x] 输出：每个 block 的势能部分和
  n_ptr    [1]         resident 原子数 n，从显存读取（graph 版每步刷新它的内容）
  cap      int         ra 的有效容量（eager 版 = n，graph 版 = 录制时的容量）
  rc       double3     cell 边长
  lcyz2    int         lc2[1]*lc2[2]
  lc2d2    int         lc2[2]
  rrCut    double      RCUT*RCUT
  Duc, Uc  double      势能截断修正常数
----------------------------------------------------------------------*/
__global__ void __launch_bounds__(TPB)
accel_per_atom(const double* __restrict__ r,
               double*       __restrict__ ra,
               const int*    __restrict__ head,
               const int*    __restrict__ lscl,
               double*       __restrict__ pe_block,
               const int*    __restrict__ n_ptr,
               int cap, double3 rc, int lcyz2, int lc2d2,
               double rrCut, double Duc, double Uc)
{
  /* 每个 warp 的势能部分和。__shared__ 内存由 block 内所有线程共享，
     位于片上，访问延迟远低于全局内存。 */
  __shared__ double wpart[NWARP];

  /* n 从显存读取，而不是作为标量参数传入。eager 版也这样做，保证两个版本的
     kernel 完全相同；graph 版必须这样做，因为标量参数会在录制时被冻结。 */
  const int n = *n_ptr;

  /* 全局线程号 -> 负责的原子号 */
  const int i = blockIdx.x*TPB + threadIdx.x;

  /* 本线程的势能贡献。不负责原子的线程保持 0，照样参与后面的规约。 */
  double pe_i = 0.0;

  /* 注意：这里不能写 "if (i >= n) return;"（early return）。
     下面的 warp_sum 使用 __shfl_down_sync(0xffffffff, ...)，要求 warp 内
     32 个线程全部执行到；__syncthreads() 也要求 block 内所有线程都执行到。
     如果最后一个 block 里 i >= n 的线程提前返回，就会违反这两个要求
     （结果未定义，可能死锁或读到垃圾值）。所以用 if / else if 把"有活干"
     和"没活干"的线程分开，然后所有线程一起进入规约。 */
  if (i < n) {
    /* ---- 线程 i：resident 原子 i ---- */
    const double rix = r[3*i+0];
    const double riy = r[3*i+1];
    const double riz = r[3*i+2];

    /* 原子 i 所在的 cell，与 host 端建链表的公式完全相同
       （double 运算后截断为 int），因此一定得到同一个 cell。
       resident 原子一定落在内部 cell（各维坐标 1..lc），所以 ±1 的邻居 cell
       都在 0..lc+1 的范围内，不会越界。 */
    const int mc0 = (int)((rix + rc.x)/rc.x);
    const int mc1 = (int)((riy + rc.y)/rc.y);
    const int mc2 = (int)((riz + rc.z)/rc.z);

    /* 力的累加器放在寄存器里，从 0 开始 —— 对应原实现先把 ra 清零再 += */
    double ax = 0.0, ay = 0.0, az = 0.0;

    /* 27 个邻居 cell（包括自己），顺序与原实现相同 */
    for (int d0 = -1; d0 <= 1; d0++)
    for (int d1 = -1; d1 <= 1; d1++)
    for (int d2 = -1; d2 <= 1; d2++) {
      const int c1 = (mc0+d0)*lcyz2 + (mc1+d1)*lc2d2 + (mc2+d2);

      /* 沿链表遍历 cell c1 中的所有原子 j（空 cell 的 head 为 EMPTY，
         循环直接结束，等价于原实现的 "if (head[c1] == EMPTY) continue;"） */
      int j = head[c1];
      while (j != EMPTY) {
        if (j != i) {                 /* 不和自己计算 */
          const double dr0 = rix - r[3*j+0];
          const double dr1 = riy - r[3*j+1];
          const double dr2 = riz - r[3*j+2];
          const double rr = dr0*dr0+dr1*dr1+dr2*dr2;
          if (rr < rrCut) {
            const double ri2 = 1.0/rr, ri6 = ri2*ri2*ri2, r1v = sqrt(rr);
            const double fcVal = 48.0*ri2*ri6*(ri6-0.5) + Duc/r1v;
            /* 只累加作用在 i 上的力（不用牛顿第三定律），所以不会有
               两个线程写同一个地址 */
            ax += fcVal*dr0;
            ay += fcVal*dr1;
            az += fcVal*dr2;
            /* 势能每对只算一次（i < j）；j 是 halo 原子（j >= n）时，
               这对原子的另一半属于邻居 rank，所以只计一半 */
            if (i < j) {
              const double vVal = 4.0*ri6*(ri6-1.0) - Uc - Duc*(r1v-RCUT);
              pe_i += (j < n) ? vVal : 0.5*vVal;
            }
          }
        }
        j = lscl[j];
      }
    }

    /* 每个分量只写一次全局内存 */
    ra[3*i+0] = ax;
    ra[3*i+1] = ay;
    ra[3*i+2] = az;
  }
  else if (i < cap) {
    /* n <= i < cap：graph 版按容量拷回 ra，这些位置必须写成确定的 0。
       这样就不需要单独的 cudaMemset 节点，也不会把上一次残留的旧数据
       拷回 host。（eager 版 cap == n，不会走到这里。） */
    ra[3*i+0] = 0.0;
    ra[3*i+1] = 0.0;
    ra[3*i+2] = 0.0;
  }
  /* i >= cap 的线程（最后一个 block 多出来的线程）什么都不写，
     但仍然带着 pe_i = 0 参与下面的规约。 */

  /* ---- block 内势能规约：warp shuffle -> shared memory -> warp shuffle ---- */
  const int lane = threadIdx.x & 31;   /* warp 内的 lane 号 0..31 */
  const int wid  = threadIdx.x >> 5;   /* block 内的 warp 号 0..NWARP-1 */

  /* 第 1 级：每个 warp 内 32 个值求和，结果在 lane 0 */
  double v = warp_sum(pe_i);
  if (lane == 0) wpart[wid] = v;

  /* 栅栏：等 block 内所有 warp 都把部分和写进 shared memory，
     第 0 号 warp 才能去读。所有线程都必须执行到这里。 */
  __syncthreads();

  /* 第 2 级：第 0 号 warp 把 NWARP 个 warp 部分和再规约一次。
     wid == 0 对整个 warp 是统一的条件（要么 32 个 lane 都进入，要么都不进），
     所以在分支里调用 __shfl_down_sync(0xffffffff, ...) 是合法的。 */
  if (wid == 0) {
    v = (lane < NWARP) ? wpart[lane] : 0.0;
    v = warp_sum(v);
    if (lane == 0) pe_block[blockIdx.x] = v;
  }
}

/*======================================================================
  4. 主机端：stream、选卡、pinned 内存
======================================================================*/

/* 全程唯一的 stream。所有拷贝和 kernel 都排在这一个 stream 上，按提交顺序
   执行。用 cudaStreamNonBlocking 创建，它不会与 legacy 默认 stream（stream 0）
   互相隐式同步。创建一次，运行期间永不销毁 —— 原 hmd_graph.cu 在重新录制时
   销毁了 stream 却没有重建，之后的调用都用到了已失效的 stream。 */
static cudaStream_t hmd_stream;

/* 选卡：1 个 MPI rank 绑定 1 张 GPU。
   MPI_Comm_split_type(..., MPI_COMM_TYPE_SHARED, ...) 把同一节点（共享内存）
   上的 rank 分到一个通信子里，在其中的 rank 号就是 local rank。
   - 如果节点上所有 GPU 对每个 rank 都可见（ndev = 节点 GPU 数），
     local_rank % ndev 让同一节点上的 rank 分别用不同的卡；
   - 如果 Slurm 已用 --gpus-per-task=1 通过 CUDA_VISIBLE_DEVICES 给每个 task
     只分配一张卡（ndev == 1），local_rank % 1 == 0，同样正确。
   每个 rank 把自己的选卡信息发给 rank 0，由 rank 0 统一打印：根据 PCI bus id
   可以确认不同 rank 是否真的在不同的物理 GPU 上（原实现中两个 rank 共用 GPU，
   会导致 context 时间片轮转）。 */
static void hmd_select_device(void) {
  MPI_Comm node;
  int local_rank, local_size, ndev = 0, dev, nprocs, k;
  char host[MPI_MAX_PROCESSOR_NAME];
  char busid[32];
  char line[256];
  char *all = NULL;
  int hlen;
  cudaDeviceProp prop;

  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, sid,
                      MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local_rank);
  MPI_Comm_size(node, &local_size);
  MPI_Comm_free(&node);

  CK(cudaGetDeviceCount(&ndev));
  dev = local_rank % ndev;   /* ndev == 0 时 cudaGetDeviceCount 已经报错退出 */
  CK(cudaSetDevice(dev));

  CK(cudaGetDeviceProperties(&prop, dev));
  CK(cudaDeviceGetPCIBusId(busid, (int)sizeof(busid), dev));
  MPI_Get_processor_name(host, &hlen);
  snprintf(line, sizeof(line),
           "  rank %d on %s: local_rank %d/%d, visible GPUs %d -> device %d"
           " (%s, PCI %s)",
           sid, host, local_rank, local_size, ndev, dev, prop.name, busid);

  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (sid == 0) all = (char*)malloc((size_t)nprocs*sizeof(line));
  MPI_Gather(line, (int)sizeof(line), MPI_CHAR,
             all,  (int)sizeof(line), MPI_CHAR, 0, MPI_COMM_WORLD);
  if (sid == 0) {
    printf("GPU binding (1 MPI rank = 1 GPU):\n");
    for (k = 0; k < nprocs; k++) printf("%s\n", all + (size_t)k*sizeof(line));
    fflush(stdout);
    free(all);
  }
}

/* 把 host 端的全局数组注册为 pinned（page-locked）内存。
   pageable 内存可能被操作系统换出，DMA 引擎不能直接访问，所以对 pageable
   内存的 cudaMemcpyAsync 会先由驱动拷进内部 pinned 暂存区，实际上是同步的。
   注册为 pinned 之后，拷贝才真正异步：调用立即返回，由 DMA 引擎在 GPU 时间线
   上执行。graph 中的 memcpy 节点同样直接对这些地址做 DMA。
   注册的是整个编译期大小（sizeof），所以之后 n / nb 怎么变化都在范围内。 */
static void hmd_pin_host_arrays(void) {
  CK(cudaHostRegister(r,    sizeof(r),    cudaHostRegisterDefault));
  CK(cudaHostRegister(ra,   sizeof(ra),   cudaHostRegisterDefault));
  CK(cudaHostRegister(head, sizeof(head), cudaHostRegisterDefault));
  CK(cudaHostRegister(lscl, sizeof(lscl), cudaHostRegisterDefault));
}

static void hmd_unpin_host_arrays(void) {
  CK(cudaHostUnregister(r));
  CK(cudaHostUnregister(ra));
  CK(cudaHostUnregister(head));
  CK(cudaHostUnregister(lscl));
}

/* main() 开头调用：选卡 -> 注册 pinned 内存 -> 创建 stream */
static void hmd_cuda_init(void) {
  hmd_select_device();
  hmd_pin_host_arrays();
  CK(cudaStreamCreateWithFlags(&hmd_stream, cudaStreamNonBlocking));
}

/* main() 结尾调用：等待 GPU 上所有工作结束，再解除 pinned 注册。
   stream、显存、cudaMallocHost 分配的缓冲和 graph exec 不在这里释放：
   它们是 compute_accel() 内部的 static 变量，进程退出、CUDA context 销毁时
   由驱动统一回收。 */
static void hmd_cuda_finalize(void) {
  CK(cudaStreamSynchronize(hmd_stream));
  hmd_unpin_host_arrays();
}

#endif /* HMD_CUDA_COMMON_CUH */
