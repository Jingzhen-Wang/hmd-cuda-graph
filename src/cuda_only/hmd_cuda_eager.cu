/*----------------------------------------------------------------------
纯 CUDA 版 hmd：1 个 MPI rank 绑定 1 张 GPU，不使用 OpenMP。

src/cuda_only/ 下有两个程序：
  hmd_cuda_eager.cu  eager 版：每步依次发出 4 次 H2D 拷贝、1 次 kernel
                     launch、2 次 D2H 拷贝、1 次同步（共 8 次 API 调用）
  hmd_cuda_graph.cu  CUDA Graph 版：把同样的操作序列录制成一个 graph，
                     每步只需 cudaGraphLaunch + 同步（共 2 次 API 调用）
两个文件除 compute_accel() 外逐字相同（包括这段文件头），可以直接用
  diff src/cuda_only/hmd_cuda_eager.cu src/cuda_only/hmd_cuda_graph.cu
对比 eager 和 graph 写法的差异。两者共用的 kernel、错误检查、选卡、pinned
内存注册等代码在 hmd_cuda_common.cuh 中。

相对原实现（src/hmd_gpu.cu、src/hmd_graph.cu，均保留未改，作为对照）的改动：
  1. 不使用 OpenMP。原实现在每个 rank 内开 nthrd 个 OpenMP 线程，每个线程
     都把完整的 r / head / lscl 拷到 GPU，结果写进私有缓冲后再串行合并；
     而且两个 rank 同时使用两张 GPU，同一张 GPU 被多个线程/进程的 context
     轮流占用。现在每个 rank 只有一个 host 线程，独占一张 GPU。
  2. 选卡：MPI_Comm_split_type 得到节点内的 local rank，
     cudaSetDevice(local_rank % ndev)；rank 0 打印每个 rank 的绑定情况。
  3. 每个 CUDA API 调用都用 CK() 检查，每次 kernel launch 后都执行
     CK(cudaGetLastError())。
  4. host 端的 r / ra / head / lscl 用 cudaHostRegister 注册为 pinned 内存，
     cudaMemcpyAsync 才是真正的异步拷贝；n 和势能部分和的 host 缓冲用
     cudaMallocHost 分配。
  5. 新 kernel accel_per_atom：每个线程负责一个 resident 原子，力和势能在
     寄存器中累加，不用 atomic；block 内用 warp shuffle 规约势能。
  6. D2H 直接写入全局 ra，不需要私有缓冲和合并循环。
  7. graph 版修复了原 hmd_graph.cu 重新录制路径的 bug：stream 创建一次、
     永不销毁；FREE_D / FREE_H 释放后立即置 NULL。

除 main() 的初始化 / 收尾部分（标记为 "***** MODIFIED (CUDA) *****"）和
compute_accel() 外，其余函数都从 src/hmd_cpu.c 逐字复制。init_params() 中
按 vthrd / thbk 调整 lc 的逻辑原样保留：这里虽然不再按线程划分 cell，
但只有这样，cell 几何（lc、rc）才和 CPU 基准完全一致。

编译：make cuda / make cuda_graph（见仓库根目录的 Makefile）
graph 版的调试开关：
  -DFORCE_RECAPTURE_EVERY=K   每 K 步强制完整重建一次（释放 -> 重新分配 ->
                              重新录制 -> ExecUpdate / Instantiate），
                              用来测试重建路径
  -DHMD_GRAPH_VERBOSE         每次（重新）录制时向 stderr 打印容量信息
----------------------------------------------------------------------*/
#include "hmd.h"
#include "hmd_cuda_common.cuh"  /* 必须在 hmd.h 之后 */

/*--------------------------------------------------------------------*/
int main(int argc, char **argv) {
/*--------------------------------------------------------------------*/
  double cpu1;

  MPI_Init(&argc,&argv); /* Initialize the MPI environment */
  MPI_Comm_rank(MPI_COMM_WORLD, &sid);  /* My processor ID */
  /* Vector index of this processor */
  vid[0] = sid/(vproc[1]*vproc[2]);
  vid[1] = (sid/vproc[2])%vproc[1];
  vid[2] = sid%vproc[2];

  /* ***** MODIFIED (CUDA) ***** 不再调用 omp_set_num_threads()：每个 rank
     只有 1 个 host 线程，驱动 1 张 GPU。
     hmd_cuda_init()：选卡 -> 注册 pinned 内存 -> 创建 stream */
  hmd_cuda_init();

  init_params();
  set_topology();
  init_conf();
  atom_copy();
  compute_accel(); /* Computes initial accelerations */

  cpu1 = MPI_Wtime();
  for (stepCount=1; stepCount<=StepLimit; stepCount++) {
    single_step();
    if (stepCount%StepAvg == 0) eval_props();
  }
  cpu = MPI_Wtime() - cpu1;
  if (sid == 0) printf("CPU & COMT = %le %le\n",cpu,comt);

  /* ***** MODIFIED (CUDA) ***** 等待 GPU 空闲，解除 pinned 注册 */
  hmd_cuda_finalize();

  MPI_Finalize(); /* Clean up the MPI environment */
  return 0;
}

/*--------------------------------------------------------------------*/
void init_params() {
/*----------------------------------------------------------------------
Initializes parameters.
----------------------------------------------------------------------*/
  int a;
  double rr,ri2,ri6,r1;
  FILE *fp;

  /* Read control parameters */
  fp = fopen("pmd.in","r");
  fscanf(fp,"%d%d%d",&InitUcell[0],&InitUcell[1],&InitUcell[2]);
  fscanf(fp,"%le",&Density);
  fscanf(fp,"%le",&InitTemp);
  fscanf(fp,"%le",&DeltaT);
  fscanf(fp,"%d",&StepLimit);
  fscanf(fp,"%d",&StepAvg);
  fclose(fp);

  /* Compute basic parameters */
  DeltaTH = 0.5*DeltaT;
  for (a=0; a<3; a++) al[a] = InitUcell[a]/pow(Density/4.0,1.0/3.0);
  if (sid == 0) printf("al = %e %e %e\n",al[0],al[1],al[2]);

  /* Compute the # of cells for linked cell lists */
  /* ***** MODIFIED (HMD) ***** divide cells into per-thread blocks */
  for (a=0; a<3; a++) {
    lc[a] = al[a]/RCUT;          /* Cell size >= potential cutoff */
    thbk[a] = lc[a]/vthrd[a];    /* # of cells assigned to each thread */
    lc[a] = thbk[a]*vthrd[a];    /* Adjust # of cells to a multiple of vthrd */
    rc[a] = al[a]/lc[a];
  }
  if (sid == 0) {
    printf("lc = %d %d %d\n",lc[0],lc[1],lc[2]);
    printf("rc = %e %e %e\n",rc[0],rc[1],rc[2]);
    printf("thbk = %d %d %d\n",thbk[0],thbk[1],thbk[2]); /* ***** MODIFIED (HMD) ***** */
  }

  /* Constants for potential truncation */
  rr = RCUT*RCUT; ri2 = 1.0/rr; ri6 = ri2*ri2*ri2; r1=sqrt(rr);
  Uc = 4.0*ri6*(ri6 - 1.0);
  Duc = -48.0*ri6*(ri6 - 0.5)/r1;
}

/*--------------------------------------------------------------------*/
void set_topology() {
/*----------------------------------------------------------------------
Defines a logical network topology.  Prepares a neighbor-node ID table,
nn, & a shift-vector table, sv, for internode message passing.  Also
prepares the node parity table, myparity.
----------------------------------------------------------------------*/
  /* Integer vectors to specify the six neighbor nodes */
  int iv[6][3] = {
    {-1,0,0}, {1,0,0}, {0,-1,0}, {0,1,0}, {0,0,-1}, {0,0,1}
  };
  int ku,a,k1[3];

  /* Set up neighbor tables, nn & sv */
  for (ku=0; ku<6; ku++) {
    /* Vector index of neighbor ku */
    for (a=0; a<3; a++)
      k1[a] = (vid[a]+iv[ku][a]+vproc[a])%vproc[a];
    /* Scalar neighbor ID, nn */
    nn[ku] = k1[0]*vproc[1]*vproc[2]+k1[1]*vproc[2]+k1[2];
    /* Shift vector, sv */
    for (a=0; a<3; a++) sv[ku][a] = al[a]*iv[ku][a];
  }

  /* Set up the node parity table, myparity */
  for (a=0; a<3; a++) {
    if (vproc[a] == 1)
      myparity[a] = 2;
    else if (vid[a]%2 == 0)
      myparity[a] = 0;
    else
      myparity[a] = 1;
  }
}

/*--------------------------------------------------------------------*/
void init_conf() {
/*----------------------------------------------------------------------
r are initialized to face-centered cubic (fcc) lattice positions.
rv are initialized with a random velocity corresponding to Temperature.
----------------------------------------------------------------------*/
  double c[3],gap[3],e[3],vSum[3],gvSum[3],vMag;
  int j,a,nX,nY,nZ;
  double seed;
  /* FCC atoms in the original unit cell */
  double origAtom[4][3] = {{0.0, 0.0, 0.0}, {0.0, 0.5, 0.5},
                           {0.5, 0.0, 0.5}, {0.5, 0.5, 0.0}};

  /* Set up a face-centered cubic (fcc) lattice */
  for (a=0; a<3; a++) gap[a] = al[a]/InitUcell[a];
  n = 0;
  for (nZ=0; nZ<InitUcell[2]; nZ++) {
    c[2] = nZ*gap[2];
    for (nY=0; nY<InitUcell[1]; nY++) {
      c[1] = nY*gap[1];
      for (nX=0; nX<InitUcell[0]; nX++) {
        c[0] = nX*gap[0];
        for (j=0; j<4; j++) {
          for (a=0; a<3; a++)
            r[n][a] = c[a] + gap[a]*origAtom[j][a];
          ++n;
        }
      }
    }
  }
  /* Total # of atoms summed over processors */
  MPI_Allreduce(&n,&nglob,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
  if (sid == 0) printf("nglob = %d\n",nglob);

  /* Generate random velocities */
  seed = 13597.0+sid;
  vMag = sqrt(3*InitTemp);
  for(a=0; a<3; a++) vSum[a] = 0.0;
  for(j=0; j<n; j++) {
    RandVec3(e,&seed);
    for (a=0; a<3; a++) {
      rv[j][a] = vMag*e[a];
      vSum[a] = vSum[a] + rv[j][a];
    }
  }
  MPI_Allreduce(vSum,gvSum,3,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);

  /* Make the total momentum zero */
  for (a=0; a<3; a++) gvSum[a] /= nglob;
  for (j=0; j<n; j++)
    for(a=0; a<3; a++) rv[j][a] -= gvSum[a];
}

/*--------------------------------------------------------------------*/
void single_step() {
/*----------------------------------------------------------------------
r & rv are propagated by DeltaT using the velocity-Verlet scheme.
----------------------------------------------------------------------*/
  int i,a;

  half_kick(); /* First half kick to obtain v(t+Dt/2) */
  for (i=0; i<n; i++) /* Update atomic coordinates to r(t+Dt) */
    for (a=0; a<3; a++) r[i][a] = r[i][a] + DeltaT*rv[i][a];
  atom_move();
  atom_copy();
  compute_accel(); /* Computes new accelerations, a(t+Dt) */
  half_kick(); /* Second half kick to obtain v(t+Dt) */
}

/*--------------------------------------------------------------------*/
void half_kick() {
/*----------------------------------------------------------------------
Accelerates atomic velocities, rv, by half the time step.
----------------------------------------------------------------------*/
  int i,a;
  for (i=0; i<n; i++)
    for (a=0; a<3; a++) rv[i][a] = rv[i][a]+DeltaTH*ra[i][a];
}

/*--------------------------------------------------------------------*/
void atom_copy() {
/*----------------------------------------------------------------------
Exchanges boundary-atom coordinates among neighbor nodes:  Makes
boundary-atom list, LSB, then sends & receives boundary atoms.
----------------------------------------------------------------------*/
  int kd,kdd,i,ku,inode,nsd,nrc,a;
  int nbnew = 0; /* # of "received" boundary atoms */
  double com1;
  MPI_Request request;

/* Main loop over x, y & z directions starts--------------------------*/

  for (kd=0; kd<3; kd++) {

    /* Make a boundary-atom list, LSB---------------------------------*/

    /* Reset the # of to-be-copied atoms for lower&higher directions */
    for (kdd=0; kdd<2; kdd++) lsb[2*kd+kdd][0] = 0;

    /* Scan all the residents & copies to identify boundary atoms */
    for (i=0; i<n+nbnew; i++) {
      for (kdd=0; kdd<2; kdd++) {
        ku = 2*kd+kdd; /* Neighbor ID */
        /* Add an atom to the boundary-atom list, LSB, for neighbor ku
           according to bit-condition function, bbd */
        if (bbd(r[i],ku)) lsb[ku][++(lsb[ku][0])] = i;
      }
    }

    /* Message passing------------------------------------------------*/

    com1=MPI_Wtime(); /* To calculate the communication time */

    /* Loop over the lower & higher directions */
    for (kdd=0; kdd<2; kdd++) {

      inode = nn[ku=2*kd+kdd]; /* Neighbor node ID */

      /* Send & receive the # of boundary atoms-----------------------*/

      nsd = lsb[ku][0]; /* # of atoms to be sent */

      /* Asynchronous exchange; no even/odd parity ordering needed */
      MPI_Irecv(&nrc,1,MPI_INT,MPI_ANY_SOURCE,10,MPI_COMM_WORLD,&request);
      MPI_Send(&nsd,1,MPI_INT,inode,10,MPI_COMM_WORLD);

      /* Independent computation while nrc is in flight:
         message buffering does not depend on the received data */
      for (i=1; i<=nsd; i++)
        for (a=0; a<3; a++) /* Shift the coordinate origin */
          dbuf[3*(i-1)+a] = r[lsb[ku][i]][a]-sv[ku][a];

      MPI_Wait(&request,&status);
      /* Now nrc is the # of atoms to be received */

      /* Send & receive information on boundary atoms-----------------*/

      MPI_Irecv(dbufr,3*nrc,MPI_DOUBLE,MPI_ANY_SOURCE,20,MPI_COMM_WORLD,
                &request);
      MPI_Send(dbuf,3*nsd,MPI_DOUBLE,inode,20,MPI_COMM_WORLD);
      MPI_Wait(&request,&status);

      /* Message storing */
      for (i=0; i<nrc; i++)
        for (a=0; a<3; a++) r[n+nbnew+i][a] = dbufr[3*i+a];

      /* Increment the # of received boundary atoms */
      nbnew = nbnew+nrc;

      /* Internode synchronization */
      MPI_Barrier(MPI_COMM_WORLD);

    } /* Endfor lower & higher directions, kdd */

    comt += MPI_Wtime()-com1; /* Update communication time, COMT */

  } /* Endfor x, y & z directions, kd */

  /* Main loop over x, y & z directions ends--------------------------*/

  /* Update the # of received boundary atoms */
  nb = nbnew;
}

/*--------------------------------------------------------------------*/
void compute_accel() {
/*----------------------------------------------------------------------
Given atomic coordinates, r[0:n+nb-1][], for the extended (i.e.,
resident & copied) system, computes the acceleration, ra[0:n-1][], for
the residents.

***** MODIFIED (CUDA) ***** eager 版

每步 8 次 CUDA API 调用（下面代码中用 [API k] 逐行标出）：
  [API 1] H2D  r       (n+nb)*3 个 double
  [API 2] H2D  head    lcxyz2 个 int
  [API 3] H2D  lscl    n+nb 个 int
  [API 4] H2D  n       1 个 int（从 pinned 的 *h_n 拷到 d_n）
  [API 5] kernel launch accel_per_atom
  [API 6] D2H  ra      n*3 个 double（直接写进全局 ra）
  [API 7] D2H  pe      nblk 个 double（每个 block 一个势能部分和）
  [API 8] cudaStreamSynchronize
另外，kernel launch 后的 cudaGetLastError() 只查询 host 端记录的错误状态，
不向 GPU 提交任何工作，不计入上面的 8 次。
（原 hmd_gpu.cu 也是每个线程每步 8 次：3 次 H2D、2 次 memset、1 次 launch、
2 次 D2H。新 kernel 自己把 ra 写全，不再需要 memset；多出来的是拷贝 n 的那次。）

GPU 时间线（同一个 stream 上的操作严格按提交顺序执行）：

  host : 建链表 | API1 API2 API3 API4 API5 API6 API7 | API8 等待 ......... | 求和 + Allreduce
  GPU  :        |  [H2D r][H2D head][H2D lscl][H2D n][ kernel ][D2H ra][D2H pe] |

  API 1~7 都是异步的：host 只是把操作放进 stream 的队列就立即返回
  （前提是 host 缓冲是 pinned 内存，见 hmd_cuda_common.cuh）。
  GPU 依次执行队列中的操作。host 在 API 8 处阻塞，直到队列清空，
  之后才能读取 ra 和 h_pe。
  eager 模式下，host 每步都要为这 8 个操作分别付出一次 API 调用开销
  （参数检查、写入命令队列等）。当体系很小、kernel 本身很短时，
  这部分开销会占据每步时间的相当一部分 —— 这正是 graph 版要消除的。
----------------------------------------------------------------------*/
  int i,a,lc2[3],lcyz2,lcxyz2,mc[3],c,b,need_ne,need_nm,nblk;
  double lpe;
  cudaStream_t s = hmd_stream;

  /* 显存与 pinned 缓冲：全部是 static 指针，跨调用保留，
     只在首次调用或容量不足时（重新）分配 */
  static double *d_r = NULL, *d_ra = NULL, *d_pe = NULL;
  static int    *d_head = NULL, *d_lscl = NULL, *d_n = NULL;
  static double *h_pe = NULL;   /* pinned：势能部分和 */
  static int    *h_n  = NULL;   /* pinned：n */
  static int cap_ne = 0, cap_nm = 0, cap_cl = 0, cap_blk = 0;

  /* Make a linked-cell list, lscl (host, unchanged from hmd_cpu.c)----*/

  for (a=0; a<3; a++) lc2[a] = lc[a]+2;
  lcyz2 = lc2[1]*lc2[2];
  lcxyz2 = lc2[0]*lcyz2;

  /* Reset the headers, head */
  for (c=0; c<lcxyz2; c++) head[c] = EMPTY;

  /* Scan atoms to construct headers, head, & linked lists, lscl */
  for (i=0; i<n+nb; i++) {
    for (a=0; a<3; a++) mc[a] = (r[i][a]+rc[a])/rc[a];
    c = mc[0]*lcyz2+mc[1]*lc2[2]+mc[2];
    lscl[i] = head[c];
    head[c] = i;
  }

  need_ne = n+nb;   /* r / lscl 需要的原子数（resident + halo） */
  need_nm = n;      /* ra 需要的原子数（resident） */

  /* 容量检查：容量不足时先释放（FREE_D / FREE_H 会把指针置 NULL）再分配。
     cudaMalloc 本身开销较大，而且会隐式同步，所以按 hmd_cap() 留出余量，
     让 n / nb 的小幅波动不会导致每步都重新分配。 */
  if (!d_r || need_ne > cap_ne) {
    FREE_D(d_r); FREE_D(d_lscl);
    cap_ne = hmd_cap(need_ne, NEMAX);
    CK(cudaMalloc((void**)&d_r,    sizeof(double)*3*cap_ne));
    CK(cudaMalloc((void**)&d_lscl, sizeof(int)*cap_ne));
  }
  if (!d_ra || need_nm > cap_nm) {
    FREE_D(d_ra); FREE_D(d_pe); FREE_H(h_pe);
    cap_nm  = hmd_cap(need_nm, NMAX);
    cap_blk = (cap_nm + TPB - 1)/TPB;
    CK(cudaMalloc((void**)&d_ra,     sizeof(double)*3*cap_nm));
    CK(cudaMalloc((void**)&d_pe,     sizeof(double)*cap_blk));
    CK(cudaMallocHost((void**)&h_pe, sizeof(double)*cap_blk));
  }
  if (!d_head || lcxyz2 > cap_cl) {
    FREE_D(d_head);
    cap_cl = lcxyz2;
    CK(cudaMalloc((void**)&d_head, sizeof(int)*cap_cl));
  }
  if (!d_n) {
    CK(cudaMalloc((void**)&d_n,     sizeof(int)));
    CK(cudaMallocHost((void**)&h_n, sizeof(int)));
  }

  /* grid 大小：每个 resident 原子一个线程，向上取整到 TPB 的整数倍。
     n == 0 时也至少启动 1 个 block（grid 为 0 是非法的 launch 配置），
     这个 block 只会写出 pe_block[0] = 0。 */
  nblk = (n + TPB - 1)/TPB;
  if (nblk < 1) nblk = 1;

  /* 先把 n 写进 pinned 缓冲。拷贝是异步的，DMA 在 GPU 执行到 [API 4] 时才读取
     *h_n；在 [API 8] 同步之前 host 不会再修改它。 */
  *h_n = n;

  /* ---- H2D：host -> device，这 4 个调用都立即返回 ---- */
  /* [API 1] 坐标：resident + halo 共 n+nb 个原子 */
  CK(cudaMemcpyAsync(d_r, r, sizeof(double)*3*need_ne,
                     cudaMemcpyHostToDevice, s));
  /* [API 2] 链表头：所有 cell（包括边界 cell） */
  CK(cudaMemcpyAsync(d_head, head, sizeof(int)*lcxyz2,
                     cudaMemcpyHostToDevice, s));
  /* [API 3] 链表 next 指针 */
  CK(cudaMemcpyAsync(d_lscl, lscl, sizeof(int)*need_ne,
                     cudaMemcpyHostToDevice, s));
  /* [API 4] resident 原子数 n（kernel 从 d_n 读取，和 graph 版的 kernel 完全相同） */
  CK(cudaMemcpyAsync(d_n, h_n, sizeof(int),
                     cudaMemcpyHostToDevice, s));

  /* ---- [API 5] kernel：nblk 个 block，每个 block TPB 个线程，0 字节动态
     shared memory，排在 stream s 上。同一 stream 上的操作按顺序执行，
     所以 kernel 一定在前面 4 次拷贝完成之后才开始。cap = n：只写 ra[0:n-1]。 */
  accel_per_atom<<<nblk, TPB, 0, s>>>(d_r, d_ra, d_head, d_lscl, d_pe, d_n,
                                      n, make_double3(rc[0], rc[1], rc[2]),
                                      lcyz2, lc2[2], RCUT*RCUT, Duc, Uc);
  CK(cudaGetLastError());   /* 检查 launch 配置错误（不计入 API 次数） */

  /* ---- D2H：device -> host，kernel 结束后才会执行 ---- */
  /* [API 6] 加速度直接写进全局 ra（pinned），不需要中间缓冲 */
  CK(cudaMemcpyAsync(ra, d_ra, sizeof(double)*3*need_nm,
                     cudaMemcpyDeviceToHost, s));
  /* [API 7] 每个 block 的势能部分和 */
  CK(cudaMemcpyAsync(h_pe, d_pe, sizeof(double)*nblk,
                     cudaMemcpyDeviceToHost, s));

  /* ---- [API 8] host 在这里阻塞，直到 stream 上的 7 个操作全部完成。
     kernel 执行中的错误（比如越界访问）也会在这里返回。 ---- */
  CK(cudaStreamSynchronize(s));

  /* host 端把 nblk 个 block 部分和加起来（顺序固定，结果确定） */
  lpe = 0.0;
  for (b=0; b<nblk; b++) lpe += h_pe[b];

  /* Global potential energy */
  MPI_Allreduce(&lpe,&potEnergy,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
}

/*--------------------------------------------------------------------*/
void eval_props() {
/*----------------------------------------------------------------------
Evaluates physical properties: kinetic, potential & total energies.
----------------------------------------------------------------------*/
  double vv,lke;
  int i,a;

  /* Total kinetic energy */
  for (lke=0.0, i=0; i<n; i++) {
    for (vv=0.0, a=0; a<3; a++) vv += rv[i][a]*rv[i][a];
    lke += vv;
  }
  lke *= 0.5;
  MPI_Allreduce(&lke,&kinEnergy,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);

  /* Energy paer atom */
  kinEnergy /= nglob;
  potEnergy /= nglob;
  totEnergy = kinEnergy + potEnergy;
  temperature = kinEnergy*2.0/3.0;

  /* Print the computed properties */
  if (sid == 0) printf("%9.6f %9.6f %9.6f %9.6f\n",
                stepCount*DeltaT,temperature,potEnergy,totEnergy);
}

/*--------------------------------------------------------------------*/
void atom_move() {
/*----------------------------------------------------------------------
Sends moved-out atoms to neighbor nodes and receives moved-in atoms
from neighbor nodes.  Called with n, r[0:n-1] & rv[0:n-1], atom_move
returns a new n' together with r[0:n'-1] & rv[0:n'-1].
----------------------------------------------------------------------*/

/* Local variables------------------------------------------------------

mvque[6][NBMAX]: mvque[ku][0] is the # of to-be-moved atoms to neighbor
  ku; MVQUE[ku][k>0] is the atom ID, used in r, of the k-th atom to be
  moved.
----------------------------------------------------------------------*/
  int mvque[6][NBMAX];
  int newim = 0; /* # of new immigrants */
  int ku,kd,i,kdd,kul,kuh,inode,ipt,a,nsd,nrc;
  double com1;
  MPI_Request request;

  /* Reset the # of to-be-moved atoms, MVQUE[][0] */
  for (ku=0; ku<6; ku++) mvque[ku][0] = 0;

  /* Main loop over x, y & z directions starts------------------------*/

  for (kd=0; kd<3; kd++) {

    /* Make a moved-atom list, mvque----------------------------------*/

    /* Scan all the residents & immigrants to list moved-out atoms */
    for (i=0; i<n+newim; i++) {
      kul = 2*kd  ; /* Neighbor ID */
      kuh = 2*kd+1;
      /* Register a to-be-copied atom in mvque[kul|kuh][] */
      if (r[i][0] > MOVED_OUT) { /* Don't scan moved-out atoms */
        /* Move to the lower direction */
        if (bmv(r[i],kul)) mvque[kul][++(mvque[kul][0])] = i;
        /* Move to the higher direction */
        else if (bmv(r[i],kuh)) mvque[kuh][++(mvque[kuh][0])] = i;
      }
    }

    /* Message passing with neighbor nodes----------------------------*/

    com1 = MPI_Wtime();

    /* Loop over the lower & higher directions------------------------*/

    for (kdd=0; kdd<2; kdd++) {

      inode = nn[ku=2*kd+kdd]; /* Neighbor node ID */

      /* Send atom-number information---------------------------------*/

      nsd = mvque[ku][0]; /* # of atoms to-be-sent */

      /* Asynchronous exchange; no even/odd parity ordering needed */
      MPI_Irecv(&nrc,1,MPI_INT,MPI_ANY_SOURCE,110,MPI_COMM_WORLD,&request);
      MPI_Send(&nsd,1,MPI_INT,inode,110,MPI_COMM_WORLD);

      /* Independent computation while nrc is in flight:
         message buffering does not depend on the received data */
      for (i=1; i<=nsd; i++)
        for (a=0; a<3; a++) {
          /* Shift the coordinate origin */
          dbuf[6*(i-1)  +a] = r [mvque[ku][i]][a]-sv[ku][a];
          dbuf[6*(i-1)+3+a] = rv[mvque[ku][i]][a];
        }

      MPI_Wait(&request,&status);
      /* Now nrc is the # of atoms to be received */

      /* Send & receive information on boundary atoms-----------------*/

      MPI_Irecv(dbufr,6*nrc,MPI_DOUBLE,MPI_ANY_SOURCE,120,MPI_COMM_WORLD,
                &request);
      MPI_Send(dbuf,6*nsd,MPI_DOUBLE,inode,120,MPI_COMM_WORLD);

      /* Independent computation while atom data is in flight:
         mark the moved-out atoms (moved here from the buffering loop) */
      for (i=1; i<=nsd; i++)
        r[mvque[ku][i]][0] = MOVED_OUT; /* Mark the moved-out atom */

      MPI_Wait(&request,&status);

      /* Message storing */
      for (i=0; i<nrc; i++)
        for (a=0; a<3; a++) {
          r [n+newim+i][a] = dbufr[6*i  +a];
          rv[n+newim+i][a] = dbufr[6*i+3+a];
        }

      /* Increment the # of new immigrants */
      newim = newim+nrc;

      /* Internode synchronization */
      MPI_Barrier(MPI_COMM_WORLD);

    } /* Endfor lower & higher directions, kdd */

    comt=comt+MPI_Wtime()-com1;

  } /* Endfor x, y & z directions, kd */

  /* Main loop over x, y & z directions ends--------------------------*/

  /* Compress resident arrays including new immigrants */

  ipt = 0;
  for (i=0; i<n+newim; i++) {
    if (r[i][0] > MOVED_OUT) {
      for (a=0; a<3; a++) {
        r [ipt][a] = r [i][a];
        rv[ipt][a] = rv[i][a];
      }
      ++ipt;
    }
  }

  /* Update the compressed # of resident atoms */
  n = ipt;
}

/*----------------------------------------------------------------------
Bit condition functions:

1. bbd(ri,ku) is .true. if coordinate ri[3] is in the boundary to
     neighbor ku.
2. bmv(ri,ku) is .true. if an atom with coordinate ri[3] has moved out
     to neighbor ku.
----------------------------------------------------------------------*/
int bbd(double* ri, int ku) {
  int kd,kdd;
  kd = ku/2; /* x(0)|y(1)|z(2) direction */
  kdd = ku%2; /* Lower(0)|higher(1) direction */
  if (kdd == 0)
    return ri[kd] < RCUT;
  else
    return al[kd]-RCUT < ri[kd];
}
int bmv(double* ri, int ku) {
  int kd,kdd;
  kd = ku/2; /* x(0)|y(1)|z(2) direction */
  kdd = ku%2; /* Lower(0)|higher(1) direction */
  if (kdd == 0)
    return ri[kd] < 0.0;
  else
    return al[kd] < ri[kd];
}
