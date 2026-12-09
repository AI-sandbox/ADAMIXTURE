# CPU results (Core i9-13950HX laptop, 16 threads, WSL2, gcc + OpenBLAS)

Same simulated data and `bench/bench.py --device cpu --threads 16`, one run each.
Baseline = upstream commit a0da0f7 (its kernels remain available with `ADAMIXTURE_CPU_FAST=0`). Times in seconds.

| Data (N x M) | K | Algorithm | Baseline total | Optimized total | Speedup | Baseline solver | Optimized solver | Final log-lik (base / opt) |
|---|---|---|---|---|---|---|---|---|
| 10k x 100k | 5 | brqn   | 36.7  | 13.4 | 2.7x | 31.9  | 11.2 | -1033397341.48 / -1033397341.48 |
| 10k x 100k | 5 | adamem | 186.8 | 45.7 | 4.1x | 182.4 | 43.5 | -1033397341.67 / -1033397341.63 |
| 20k x 200k | 5 | brqn   | 129.7 | 44.2 | 2.9x | 113.2 | 36.5 | -4134999591.40 / -4134999591.40 |
| 2k x 50k   | 5 | brqn   | 3.61  | 1.41 | 2.6x | 2.51  | 0.82 | -103306923.06 / -103306923.06 |
| 2k x 50k   | 5 | adamem | 17.1  | 5.18 | 3.3x | 15.9  | 4.54 | -103306923.09 / -103306923.09 |

brqn takes the same number of iterations; Adam-EM can differ by a few checks (float32 EM
statistics), with the same final log-likelihood to ~0.05 and the same Q RMSE vs. the truth.
At 32 threads, 10k x 100k brqn goes from 44.0 s to 12.8 s (the baseline is slower at 32 than
at 16 threads, partly because idle OpenBLAS workers spin; `OPENBLAS_THREAD_TIMEOUT` fixes that).

Phase / kernel times at 10k x 100k, K = 5, 16 threads (original -> fused):

| | time |
|---|---|
| Q SQP update (grad + Hessian + QP) | 861 -> ~207 ms |
| P SQP update | 632 -> ~170 ms |
| log-likelihood | 195 -> ~150 ms |
| one EM / Adam-EM pass | ~850 -> ~240 ms |
| randomized SVD (5 power its.) | 1.80 -> 0.90 s |
| ALS, one start | 0.43 -> 0.26 s |

The laptop is power-limited (OpenBLAS sgemm itself scales only ~4x from 1 to 8+ threads), so
the kernels were tuned for instruction count: AVX2 float32 passes over the packed genotypes
with float64 accumulation, a centered Q-Hessian form that avoids cancellation when h -> 1,
float64 log-likelihood with one vector log per 8 SNPs, SVD passes that decode genotype tiles
in L2 instead of materialising float chunks, and ALS half-steps fused into one parallel pass.

# GPU results (RTX 4080 Laptop, 12 GB, WSL2, torch 2.6 + CUDA 12.4)

Simulated data (`bench/simulate.py`, Fst 0.1, true K = 5), `bench/bench.py`, one run each.
Baseline = upstream commit a0da0f7. Times in seconds.

| Data (N x M) | K | Algorithm | Baseline total | Optimized total | Speedup | Baseline solver | Optimized solver | Final log-lik (base / opt) |
|---|---|---|---|---|---|---|---|---|
| 10k x 100k | 5 | brqn   | 79.8  | 1.40 | 57x | 73.5  | 0.58 | -1033397341.39 / -1033397341.50 |
| 10k x 100k | 5 | adamem | 224.6 | 3.83 | 59x | 219.6 | 3.05 | -1033397341.70 / -1033397341.66 |
| 20k x 200k | 5 | brqn   | 409.7 | 4.31 | 95x | 396.7 | 2.90 | -4134999591.36 / -4134999591.44 |
| 20k x 200k | 5 | adamem | 942.4 | 11.4 | 82x | 931.8 | 10.1 | -4134999592.29 / -4134999592.45 |
| 2k x 50k   | 2 | brqn   | 23.0  | 2.16 | 11x | 18.4  | 0.16 | -105061113.61 / -105061113.67 |
| 2k x 50k   | 8 | brqn   | 276.8* | 5.4 | -   | 153.7 | 2.8-4.0 | -103210038.85 / -103210020.25 |
| 2k x 50k   | 12 | brqn  | 1346.4* | 29.3 | - | 1217.9 | 24.2 | -103083669.82 / -103083669.60 |

\* includes ~120 s of one-off JIT extension compilation in setup (baseline and optimized shared
the extension cache in those runs); solver times are comparable.

Q accuracy vs. the simulated truth is unchanged (RMSE 0.00608 at 10k x 100k, 0.00439 at
20k x 200k). Peak GPU memory drops (e.g. 8.5 GB -> 1.2 GB for 20k x 200k brqn), which also
lets larger matrices stay resident on the GPU instead of being streamed.

Kernel times at 10k x 100k (ms), original float64 PyTorch -> fused:

| | K=5 | K=8 | K=12 | K=16 |
|---|---|---|---|---|
| Q pass (grad + Hessian) | ~940 -> 7.5 | 13.4 | 25.7 | 43.6 |
| P pass (grad + Hessian) | ~1970 -> 9.6 -> 5.3 | 29.2 -> 8.7 | 27.3 -> 15.1 | 40.2 -> 21.6 |
| log-likelihood | ~357 -> 7.0 | 7.4 | 10.1 | 14.3 |
| SQP P solve | 0.5 | 7.0 | 38 -> 15 | 103 -> 26 |
| Adam-EM statistics | 1190 -> 10.2 -> 9.4 | 27.7 -> 11.0 | 21.5 -> 14.2 | |
| randomized SVD (whole) | 279 -> 82 -> 42 | | | |

The second arrow is the later P-side kernel round (`bench/kexp/`). The P pass and the Adam-EM A/B
pass now use an owner layout that mirrors the Q pass. Each thread owns one SNP, keeps float P and
1 - P in registers, and streams individuals, reading the Q tile as broadcast float4 loads; the
earlier kernels split each SNP over 8 lanes and combined them with shuffles. Most of the gain came
from the SASS. Under register pressure, nvcc rematerialised float(P) and float(1 - P) inside the
hot loop from the float64 P (a DADD plus F2F conversions per genotype). FP64 runs at 1/64 rate on
this GPU, so the P pass was 2-4x slower than its arithmetic for K >= 5. An empty `asm volatile`
barrier (`pin_reg`) now keeps them in registers. The pin alone gave K = 8 24.5 -> 12.3 ms; the
owner layout took it to 8.7 ms. Every K from 2 to 16 is 1.2-1.6x faster than the pinned old
layout (K = 3: 4.8 -> 3.5 ms). `tests/test_fused_snp_passes.py` checks both passes against float64
references for K = 1-16, with odd shapes, missing data, chunking and the split-individual grid.
Brqn solver times after this round: 20k x 200k K5 3.10 -> 2.23 s, 10k x 100k K5 0.58 -> 0.49 s,
10k x 100k K3 1.09 -> 0.97 s, missing-data set 0.32 -> 0.26 s, 2k x 50k K8 4.00 -> 2.99 s.

Other P-side layouts tried (`bench/kexp/p_exp.cu`) on the tiled kernel:
- Q tiles of 128-1024 individuals.
- 4-16 warps per block.
- Interleaved Q.
- Register caps.
- 2 or 4 SNPs per thread.
- Precomputed q_k q_l products in shared memory.

None of these beat the pinned owner layout with 1 SNP per thread and 256-individual tiles.

## GPU ALS initialisation

After the kernel rounds, ALS (3 random starts by default) cost about as much as the solver. Each
ALS iteration is a few skinny GEMMs and two bounded least-squares solves. In float64 each GEMM took
0.3-0.6 ms on this GPU (FP64 is 1/64 rate). At 10k x 100k K5 one start ran 54 iterations in
0.154 s. Three changes (`bench/kexp/als_ops.py` times the individual operations):

1. **Float32 products.** On CUDA, the V^T Q, Z (V^T Q), P^T (w P) and V (Z^T P) products now run
   in float32 and are cast back to float64. The K x K systems, the BVLS solves, the iterates and
   the convergence test stay in float64. For example, the P target went from 0.48 to 0.06 ms. MPS
   already ran the whole ALS in float32.
2. **BVLS.** The batched solver inverted A with `linalg_inv_ex` and formed the unconstrained
   solution with a float64 matmul before its kernel ran (0.53 ms for the P solve). Now a one-block
   Gauss-Jordan kernel inverts A and each row's thread forms its own unconstrained start (0.23 ms).
   The new kernel also copies its inputs to contiguous memory; the old one read non-contiguous B
   as if it were contiguous. `tests/test_bvls_cuda.py` checks the KKT conditions for K = 1-64,
   compares against `torch.linalg.solve` when no bound is active, and covers non-contiguous inputs.
3. **Deferred convergence check.** The RMSE of iteration i is copied to pinned memory without
   blocking and read after iteration i + 1 has been queued. The host therefore no longer stalls the
   GPU every iteration. The iterate kept, and the stopping iteration, are the same as before.

One start at 10k x 100k K5: 0.154 -> 0.065 s, still 54 iterations. ALS phase in `bench.py` (s):

| Data (N x M) | K | Before | After |
|---|---|---|---|
| 20k x 200k | 5 | 0.84 | 0.32-0.37 |
| 10k x 100k | 5 | 0.47 | 0.18-0.20 |
| 10k x 100k | 3 | 0.78 | 0.26 |
| 2k x 50k   | 8 | 1.27 | 0.47-0.51 |

The float32 products change the initial point slightly: the initial log-likelihood is a few
units higher at 10k and 20k. Final log-likelihoods move within the solvers' stopping noise
(20k K5 brqn -4134999591.69 -> -.42, sqpjump -.37 -> -.34). K = 8 on 2k x 50k is chaotic
either way (brqn -103209978, sqpjump -103210049). The randomized SVD (0.2-0.8 s) is now the
largest part of initialisation.

## GPU randomized SVD

The randomized SVD is almost entirely its passes over the packed genotypes: one X^T U pass to
start, then an X V and an X^T U pass per power iteration (4 at the defaults), then a final X V
pass. The L x L eigensolves take about 0.5 ms each. Two kernel changes
(`bench/kexp/svd_time.py` times each pass):

1. **X V (`svd_xv`) in the owner layout of the P pass.** Each thread owns SP SNPs of one byte
   row (SP = 4 for L <= 24, else 2) and streams the individuals. The V tile is a contiguous slice
   of V, read as broadcast float4 loads, so each load feeds 4 SP FMAs. The old kernel split each
   byte row over a warp and reduced with shuffles.
2. **X^T U (`svd_xtu`) with 2 individuals per thread** for L <= 32 (4 was slower; at L >= 40 it
   makes no difference). The U tile is zero padded to whole bytes, so the 4 SNPs of a byte always
   run unrolled.

Pass times (ms), old -> new, L = max(K + 10, 20) padded to a bucket:

| Data (N x M) | L | X V | X^T U |
|---|---|---|---|
| 20k x 200k | 20 | 36.9 -> 13.9 | 19.5 -> 15.1 |
| 10k x 100k | 20 | 9.4 -> 3.5 | 4.6 -> 3.6 |
| 10k x 100k | 28 | 18.3 -> 5.3 | |
| 10k x 100k | 40 | 19.2 -> 5.9 | 8.3 -> 8.6 |
| 10k x 100k | 64 | 40.5 -> 9.2 | 13.1 -> 14.0 |

Whole SVD, warm: 20k x 200k 0.286 -> 0.151 s, 10k x 100k 0.080 -> 0.042 s.
`tests/test_fused_svd_passes.py` checks both passes against float64 references for every rank
bucket, with odd shapes, missing data, the per-SNP scale, chunking and the split-individual grid.
The summation order changes, so the SVD, and with it the ALS start, moves at float32 rounding
level.

In `bench.py` the setup + SVD phase includes one-off costs: CUDA library initialisation, first
kernel loads, and the frequency pass. It went 0.65-0.79 -> 0.44-0.47 s at 20k x 200k and stayed
about 0.25 s at 10k x 100k. Because the start moves slightly, the solver iteration counts move
too. 20k K5: brqn 14 -> 12 iterations, sqpjump 11 -> 10. 10k K3 sqpjump: 26 -> 36. The final
log-likelihoods agree within stopping noise. The chaotic K = 8 run on 2k x 50k changed the most:
sqpjump went 199 -> 538 iterations (2.2 -> 5.7 s) and reached a better optimum (-103209953 vs.
-103210049; brqn -103210011).

# New solver: `--algorithm sqpjump` (GPU and CPU)

SQP block relaxation with adaptive slow-mode jumps (`adamixture/model/sqp_jump_gpu.py`).
Measuring BR-QN on these problems (`bench/slow_mode.py`) shows that after a few sweeps the
iterates move along essentially one direction (successive increments have cosine ~0.999) and
shrink geometrically (rate rho ~ 0.91-0.97 per sweep). Each sqpjump iteration runs BR-QN's two
SQP sweeps x -> x1 -> x2, estimates rho = <u, v>/<u, u> from the two increments, and jumps over
the rest of the geometric tail: y = x2 + kappa * rho/(1 - rho) * (x2 - x1). In the spirit of
Adam's per-run step size, kappa is an adaptive, remembered step multiplier: it grows after a clear
gain and halves otherwise. A jump that gains more than tol costs a single log-likelihood
evaluation. Otherwise the double sweep is evaluated too and the better point is kept. BR-QN
evaluates two to five log-likelihoods per iteration. The module also supports a multi-mode
version (secant history depth > 1, eigenvalue-clipped); depth 1 was fastest in every case
except over-specified K, where it ties.

Because its iterations are cheaper and gain a little less each in the slow tail, sqpjump stops
when an iteration gains less than 0.3 * tol (BR-QN: tol).

End to end (`bench/bench.py`, same SVD + ALS start, RTX 4080 Laptop; brqn and sqpjump
interleaved, two rounds, times in seconds; with the faster P-pass kernels above, which speed up
both solvers):

| Data (N x M) | K | brqn solver | sqpjump solver | brqn total | sqpjump total | Final log-lik (brqn / sqpjump) |
|---|---|---|---|---|---|---|
| 20k x 200k | 5 | 2.23-2.24 | 1.49-1.53 | 3.65-3.74 | 2.97-3.10 | -4134999591.686 / -4134999591.373 |
| 10k x 100k | 5 | 0.49 | 0.41-0.42 | 1.21-1.24 | 1.16-1.18 | -1033397341.499 / -1033397341.392 |
| 10k x 100k | 3 | 0.97-0.99 | 0.92 | 2.02-2.03 | 1.96 | -1044227398.251 / -1044227398.308 |
| 3k x 30k, 10% missing | 5 | 0.26 | 0.21-0.22 | 0.86-0.90 | 0.82-0.83 | -88741419.808 / -88741419.109 |
| 2k x 50k | 5 | 0.074-0.085 | 0.050-0.052 | 0.65-0.67 | 0.60-0.64 | -103306923.052 / -103306923.048 |
| 2k x 50k | 2 | 0.12-0.13 | 0.16 | 0.87-0.92 | 0.92-0.93 | -105061113.390 / -105061113.403 |
| 2k x 50k | 8 | 2.98-3.00 | 3.06-3.10 | 4.43-4.44 | 4.49-4.52 | -103210021.239 / -103210019.096 |

Final log-likelihoods are reproducible run to run. sqpjump ends within 0.06 of BR-QN or above it.
Q accuracy vs. the simulated truth is identical (RMSE 0.00608 at 10k x 100k, 0.00439 at
20k x 200k). Peak GPU memory is 8-33% lower (two flat history vectors instead of BR-QN's
three-column U, V, U - V buffers). The solver gain is largest on large inputs, where every
skipped log-likelihood pass is expensive (20k x 200k: 33% less solver time, 19% less total). With
the faster kernels the gap narrowed elsewhere: 6-36% on the other K <= 5 sets. sqpjump is slower
at K = 2 (twice the iterations of BR-QN) and ties at K = 8. On small inputs the total is dominated
by SVD + ALS initialization.

Over-specified K (K = 8 on K = 5 data) is the hard case. The likelihood is nearly flat along
directions that split populations and every solver crawls. There, the point where |dLL| < tol
fires moves by several units under small changes. Upstream BR-QN, for example, stopped 18.6
below the current BR-QN on this set (table above). Before the kernel round sqpjump ended 4 below
BR-QN in 11% less time; it now ends 2.1 above it in 2% more time.

On CPU (`adamixture/model/sqp_jump.py`, 16 threads), sqpjump is roughly neutral versus BR-QN:

| Data | Solver time |
|---|---|
| 2k x 50k K5 | 0.68 vs 0.66 s |
| 3k x 30k missing | 9.64 vs 10.20 s (+0.43 log-lik) |
| 10k x 100k K5 | 7.94 vs 7.50 s (10 vs 8 iterations, +0.035 log-lik) |

Solver-only comparison from the same cached ALS start (`bench/opt_lab.py`, fastest of 3-4
interleaved runs; `t->brqn` = time at which the run first reached BR-QN's final
log-likelihood):

| Data | K | brqn | sqpjump | d log-lik | sqpjump t->brqn |
|---|---|---|---|---|---|
| 20k x 200k | 5 | 3.02 | 1.82 | +0.07 | 1.63 |
| 10k x 100k | 5 | 0.59 | 0.51 | +0.11 | 0.41 |
| 10k x 100k | 3 | 1.09 | 0.99 | +0.14 | 0.97 |
| 3k x 30k, missing | 5 | 0.43 | 0.30 | +0.22 | - |
| 2k x 50k | 5 | 0.067 | 0.039 | +0.005 | 0.041 |

Candidates tried in `bench/opt_lab.py` from the same start (10k x 100k, K = 5, brqn 0.57-0.68 s)
before settling on the jump:

| Candidate | Solver time | d log-lik vs brqn |
|---|---|---|
| Anderson acceleration (depth 2/4/8) | ~0.47 | +0.10, but -6.5 on the missing-data set and -641 at K = 8 |
| Anderson + block/Adam-style diagonal preconditioning | 0.51-0.53 | slower than plain Anderson |
| Nesterov with an Adam-style (second-moment) step | 0.66 | +0.003 |
| SQUAREM | 0.82 | -0.08 |
| Nesterov momentum with restart | 0.55 | -0.01 |
| Adam-style SNR momentum on the SQP direction | 0.94 | -0.97 |
| Per-coordinate Aitken extrapolation | fails | -1.0 to -4.8 |
| Plain block relaxation | 1.02 | -1.6 |
| EMA-smoothed rho (Adam-style first moment) for the jump | 0.56-1.5 | slower than raw rho everywhere |

Thermal note for this laptop: sustained runs push the GPU to 80-84 C. One long benchmark
session ended in a WHEA fatal-hardware-error reboot, so `opt_lab.py` now waits for the GPU to cool
before each run (`--cool`, default 70 C; raise it if the idle temperature is higher).
