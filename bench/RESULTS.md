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
