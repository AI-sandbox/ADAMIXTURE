# GPU benchmarks

Scripts used to measure and validate the fused CUDA path.

| Script | Purpose |
|---|---|
| `simulate.py` | Simulate a packed genotype matrix with known P / Q (`--n --m --k --out`). |
| `bench.py` | End-to-end run (setup + SVD, ALS, solver) for one K; prints phase times, final log-likelihood and Q RMSE vs. the truth. `--algorithm brqn\|adamem`, `--json` appends a result line. |
| `micro.py` | Per-kernel timings (Q pass, P pass, log-likelihood, SQP solves) and accuracy against the float64 PyTorch reference. |
| `check_em.py` | Fused Adam-EM statistics vs. the reference `em_batch_math`. |
| `check_svd.py` | Fused randomized SVD vs. the original chunked path. |
| `check_stream.py` | Fused kernels with G streamed from the CPU vs. G resident on the GPU. |
| `prof_als.py`, `time_als_parts.py` | ALS initialisation profiling. |

Example:

```bash
python bench/simulate.py --n 10000 --m 100000 --k 5 --out sim.npz
python bench/bench.py --data sim.npz --k 5
ADAMIXTURE_FUSED=0 python bench/bench.py --data sim.npz --k 5   # original PyTorch path
```

## Environment knobs

| Variable | Default | Effect |
|---|---|---|
| `ADAMIXTURE_FUSED` | `1` | `0` disables the fused packed-genotype kernels (original PyTorch path). |
| `ADAMIXTURE_SQP_WARP` | `1` | `0` forces the one-problem-per-thread SQP kernels for 8 < K <= 32. |
| `ADAMIXTURE_QNI` / `ADAMIXTURE_LNI` / `ADAMIXTURE_ENI` | by K | Individuals per thread in the Q pass / log-likelihood / EM T pass. |
