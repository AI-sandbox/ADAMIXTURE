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
| P pass (grad + Hessian) | ~1970 -> 9.6 | 29.2 | 27.3 | 40.2 |
| log-likelihood | ~357 -> 7.0 | 7.4 | 10.1 | 14.3 |
| SQP P solve | 0.5 | 7.0 | 38 -> 15 | 103 -> 26 |
| Adam-EM statistics | 1190 -> 10.2 | | | |
| randomized SVD (whole) | 279 -> 82 | | | |

# New solver: `--algorithm sqpjump` (GPU)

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
when an iteration gains less than 0.3 * tol (BR-QN: tol). With that, it ends at or above
BR-QN's log-likelihood on the K <= 5 sets below.

End to end (`bench/bench.py`, same SVD + ALS start, RTX 4080 Laptop; brqn and sqpjump
interleaved, two rounds, times in seconds):

| Data (N x M) | K | brqn solver | sqpjump solver | brqn total | sqpjump total | Final log-lik (brqn / sqpjump) |
|---|---|---|---|---|---|---|
| 20k x 200k | 5 | 3.08-3.12 | 1.84 | 4.58-4.74 | 3.38-3.40 | -4134999591.444 / -4134999591.376 |
| 10k x 100k | 5 | 0.58 | 0.51-0.52 | 1.32-1.35 | 1.27-1.34 | -1033397341.498 / -1033397341.392 |
| 10k x 100k | 3 | 1.09 | 0.96-0.99 | 2.17-2.18 | 2.05-2.06 | -1044227398.251 / -1044227398.112 |
| 3k x 30k, 10% missing | 5 | 0.32 | 0.26 | 0.96-0.97 | 0.97-0.99 | -88741419.202 / -88741419.200 |
| 2k x 50k | 5 | 0.095 | 0.057 | 0.70 | 0.70 | -103306923.052 / -103306923.048 |
| 2k x 50k | 2 | 0.147 | 0.146 | 0.96 | 0.93 | -105061113.599 / -105061113.608 |
| 2k x 50k | 8 | 4.00 | 3.55 | 5.55 | 5.09 | -103210020.249 / -103210024.279 |

Q accuracy vs. the simulated truth is identical (RMSE 0.00608 at 10k x 100k, 0.00439 at
20k x 200k). Peak GPU memory is 8-26% lower (two flat history vectors instead of BR-QN's
three-column U, V, U - V buffers). The solver gain is largest on large inputs, where every
skipped log-likelihood pass is expensive (20k x 200k: 41% less solver time, 27% less total). On
small inputs the total is dominated by SVD + ALS initialization.

Over-specified K (K = 8 on K = 5 data) is the hard case. The likelihood is nearly flat along
directions that split populations and every solver crawls. There, the point where |dLL| < tol
fires moves by several units under small changes. Upstream BR-QN, for example, stopped 18.6
below the current BR-QN on this set (table above). sqpjump ends 4 below BR-QN in 11% less time.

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
