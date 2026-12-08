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
