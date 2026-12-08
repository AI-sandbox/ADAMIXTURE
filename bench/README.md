# Benchmarks

Scripts used to measure and validate the fused GPU (CUDA) and CPU (AVX2) paths.
Results are in [RESULTS.md](RESULTS.md).

| Script | Purpose |
|---|---|
| `simulate.py` | Simulate a packed genotype matrix with known P / Q (`--n --m --k --out`). |
| `bench.py` | End-to-end run (setup + SVD, ALS, solver) for one K; prints phase times, final log-likelihood and Q RMSE vs. the truth. `--algorithm brqn\|adamem`, `--device gpu\|cpu`, `--threads` (CPU), `--json` appends a result line. |
| `micro.py` | GPU per-kernel timings (Q pass, P pass, log-likelihood, SQP solves) and accuracy against the float64 PyTorch reference. |
| `micro_cpu.py` | CPU per-kernel timings (Q SQP update, P SQP update, log-likelihood); `--save` / `--compare` keep and compare the updated P / Q. |
| `check_em.py` | Fused GPU Adam-EM statistics vs. the reference `em_batch_math`. |
| `check_svd.py` | Fused GPU randomized SVD vs. the original chunked path. |
| `check_stream.py` | Fused GPU kernels with G streamed from the CPU vs. G resident on the GPU. |
| `check_cpu_q.py` | Fused vs. original CPU Q-pass Hessian / gradient (full and simplex-tangent errors), P update and log-likelihood. |
| `check_cpu_em.py` | Fused vs. original CPU EM, Adam-EM and EM-target steps. |
| `svd_cpu.py` | CPU randomized SVD timing (`ADAMIXTURE_CPU_FAST=0` for the original chunked BLAS passes). |
| `prof_als.py`, `time_als_parts.py` | ALS initialisation profiling. |

Example:

```bash
python bench/simulate.py --n 10000 --m 100000 --k 5 --out sim.npz
python bench/bench.py --data sim.npz --k 5                                   # GPU
ADAMIXTURE_FUSED=0 python bench/bench.py --data sim.npz --k 5                # original PyTorch path
python bench/bench.py --data sim.npz --k 5 --device cpu --threads 16         # CPU
ADAMIXTURE_CPU_FAST=0 python bench/bench.py --data sim.npz --k 5 --device cpu --threads 16  # original CPU kernels
```

## Environment knobs

| Variable | Default | Effect |
|---|---|---|
| `ADAMIXTURE_FUSED` | `1` | `0` disables the fused packed-genotype GPU kernels (original PyTorch path). |
| `ADAMIXTURE_SQP_WARP` | `1` | `0` forces the one-problem-per-thread SQP kernels for 8 < K <= 32. |
| `ADAMIXTURE_QNI` / `ADAMIXTURE_LNI` / `ADAMIXTURE_ENI` | by K | Individuals per thread in the GPU Q pass / log-likelihood / EM T pass. |
| `ADAMIXTURE_CPU_FAST` | `1` | `0` restores the original CPU kernels (Q / P SQP passes, log-likelihood, EM, SVD passes, ALS loop). The SQP, log-likelihood, EM and SVD kernels need the AVX2 + FMA build (elsewhere the original ones are used); the fused ALS loop is plain C and runs on every build, ARM included. At run time: `set_fast(False)` in `sqp`, `tools`, `em` and `bvls` (ALS). |
| `OPENBLAS_THREAD_TIMEOUT` | `4` (set by `import adamixture`) | Idle OpenBLAS workers sleep almost immediately instead of spinning, so they do not compete with the OpenMP kernels. |
