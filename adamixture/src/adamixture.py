from __future__ import annotations

import logging
import sys
import time
from typing import Any

import numpy as np

from ..model.als import ALS
from ..model.br_qn import optimize_original
from ..model.em_adam import optimize_parameters
from ..model.svd import RSVD
from . import utils
from .compat import Device, require_torch
from .utils_c import em, tools

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# BR-QN tail jumps switch on once an iteration changes the log-likelihood by less than this
# fraction of it. From then on each iteration also tries a slow-mode jump (as in sqpjump) and
# keeps it only if it raises the log-likelihood. This shortens the slow tail that dominates
# run time when K exceeds the structure in the data. 0 disables the jumps.
DEFAULT_TAIL_JUMP = 1e-8

def setup(G: Any, N: int, M: int, K_max: int, seed: int, power: int,
          tol_svd: float, chunk_size: int, device: str | Any, original: bool = False,
          init_original: str = 'random', q_hist: int = 3, compute_svd: bool = True,
          solver: str = 'brqn') -> tuple:
    """
    Description:
    One-time initialisation shared across all K values in a sweep:
    device setup, CUDA extension loading, GPU memory management,
    allele frequency calculation, and Randomized SVD with K_max.

    Args:
        G (torch.Tensor | np.ndarray): Input genotype matrix.
        N (int): Number of individuals.
        M (int): Number of SNPs.
        K_max (int): Maximum K in the sweep (used for SVD rank and GPU memory estimate).
        seed (int): Random seed.
        power (int): Power iterations for Randomized SVD.
        tol_svd (float): Convergence tolerance for SVD.
        chunk_size (int): Chunk size for batched operations.
        device (str): Target device string ('cpu', 'cuda', 'mps').
        original (bool): If True, run original ADMIXTURE after initialization.
        init_original (str): Initialization method ('random' or 'svd').
        q_hist (int): ZAL-QN history depth used when original is True.
        compute_svd (bool): If True, compute Randomized SVD. If False, return
            None for U, S, V (frequencies are still computed). Defaults to True.

    Returns:
        tuple: (device_obj, threads_per_block, f, U, S, V, G) where G may
               have been moved to GPU.
    """
    device_obj = Device(device)
    if device_obj.type == "cpu":
        G = utils.ensure_packed(G, M)
    if device_obj.type != 'cpu':
        require_torch()
    if device_obj.type == 'mps':
        try:
            import torch._inductor.config as inductor_config
            inductor_config.max_autotune_gemm = False
        except (ImportError, AttributeError):
            pass

    log.info(f"    Running on {str(device_obj).upper()}.\n")
    utils.load_extensions(device_obj)
    threads_per_block = utils.get_tuning_params(device_obj)

    if original and init_original == 'random':
        if device_obj.type != 'cpu':
            algorithm = solver if solver in ('brqn', 'sqpjump') else 'brqn'
            G = utils.manage_gpu_memory(
                G,
                device_obj,
                M,
                N,
                K_max,
                chunk_size,
                algorithm,
                q_hist,
                include_initialization=False,
            )
        log.info("    Skipping SVD; --init random uses random + EM initialization.\n")
        return device_obj, threads_per_block, None, None, None, None, G

    if device_obj.type == 'cpu':
        f = utils.calculate_frequencies_cpu(G, M, N, chunk_size)
        log.info("    Frequencies calculated...\n")
        if compute_svd:
            log.info("    Running SVD...\n")
            U, S, V = RSVD(G, N, M, f, K_max, seed, power, tol_svd)
        else:
            U, S, V = None, None, None
    else:
        algorithm = (solver if solver in ('brqn', 'sqpjump') else 'brqn') if original else 'adamem'
        G = utils.manage_gpu_memory(G, device_obj, M, N, K_max, chunk_size, algorithm, q_hist)

        f = utils.calculate_frequencies_gpu(G, M, chunk_size, device_obj, threads_per_block)
        log.info("    Frequencies calculated.\n")
        if compute_svd:
            log.info("    Running SVD on GPU...\n")
            from ..model.svd_gpu import SVD_gpu
            U, S, V = SVD_gpu(G, N, M, f, K_max, seed, power, tol_svd,
                              chunk_size, device_obj.torch_device, threads_per_block)
        else:
            U, S, V = None, None, None

    return device_obj, threads_per_block, f, U, S, V, G


def initialize_em_cpu(G: np.ndarray, seed: int, M: int, N: int, K: int,
                      n_steps: int = 5, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Description:
    Initializes P and Q randomly on CPU and runs a few EM priming steps.

    Args:
        G (np.ndarray): Genotype matrix (M x N, uint8).
        seed (int): Random seed.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        K (int): Number of ancestral populations.
        n_steps (int): Number of EM priming steps. Defaults to 5.
        verbose (bool): Whether to log the priming step header. Defaults to True.

    Returns:
        tuple[np.ndarray, np.ndarray]: Initialized (P, Q) matrices.
    """
    G = utils.ensure_packed(G, M)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    ws_bytes = em.em_workspace_bytes(M, N, K, False)
    try:
        P = rng.random(size=(M, K), dtype=np.float64)
        Q = rng.random(size=(N, K), dtype=np.float64)
        tools.mapP_d(P, M, K)
        tools.mapQ_d(Q, N, K)

        T = np.empty_like(Q)
        inv_q_bat = np.empty(N, dtype=np.float64)
        scratch = np.empty(ws_bytes, dtype=np.uint8)
    except MemoryError as exc:
        req_mb = (((M + 2 * N) * K + N) * 8 + ws_bytes) / (1024 ** 2)
        raise MemoryError(
            f"Out of memory allocating CPU EM initialization buffers (~{req_mb:.1f} MiB required for M={M}, N={N}, K={K})."
        ) from exc

    em.precompute_inv_q_bat_packed(G, inv_q_bat, M, N)

    if verbose:
        log.info(f"    Random initialization + {n_steps} EM initial steps...")
    for _ in range(n_steps):
        em.em_step_inplace(G, P, Q, T, inv_q_bat, K, M, N, scratch)

    log.info(f"        Total EM initialization time={time.time() - t0:.3f}s")
    return P, Q


def initialize_em_gpu(G: Any, seed: int, M: int, N: int, K: int,
                      device_obj: Any, chunk_size: int, threads_per_block: int,
                      n_steps: int = 5, verbose: bool = True) -> tuple[Any, Any]:
    """
    Description:
    Initializes P and Q randomly on GPU and runs a few EM priming steps.
    """
    torch = require_torch()
    from ..model.em_adam_gpu import EMAdamOptimizer

    t0 = time.time()
    dtype = utils.get_dtype(device_obj)
    rng = np.random.default_rng(seed)
    P_np = rng.random(size=(M, K), dtype=np.float64)
    Q_np = rng.random(size=(N, K), dtype=np.float64)
    np.clip(P_np, 1e-5, 1.0 - 1e-5, out=P_np)
    np.clip(Q_np, 1e-5, 1.0 - 1e-5, out=Q_np)
    Q_np /= Q_np.sum(axis=1, keepdims=True)
    P = torch.from_numpy(P_np).to(device=device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj, dtype=dtype)
    Q = torch.from_numpy(Q_np).to(device=device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj, dtype=dtype)

    optimizer = EMAdamOptimizer(
        P.shape, Q.shape, 0.0, 0.0, 0.0, 0.0,
        device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj,
        allocate_adam_state=False,
    )
    unpacker = utils.get_unpacker(device_obj, threads_per_block)

    if verbose:
        log.info(f"    Random initialization + {n_steps} EM initial steps...")
    for _ in range(n_steps):
        optimizer.run_em_step(G, P, Q, M, chunk_size, unpacker)
        P.copy_(optimizer.P_EM)
        Q.copy_(optimizer.Q_EM)

    log.info(f"        Total EM initialization time={time.time() - t0:.3f}s")
    return P, Q


def run_als(G: "torch.Tensor | np.ndarray", U: Any, S: Any, V: Any,
            f: "np.ndarray | torch.Tensor", seed: int, M: int, N: int, K: int,
            max_als: int, tol_als: float, beta_als: float, als_starts: int,
            device_obj: "Device | Any", chunk_size: int,
            threads_per_block: int) -> tuple:
    """
    Description:
    Runs ALS from ``als_starts`` random P initialisations (seeds ``seed``,
    ``seed + 1000``, ...) on the same SVD factors and keeps the start with the
    highest log-likelihood. A single ALS start occasionally lands in a poor
    mode; the SVD is shared, so extra starts only cost ALS iterations.

    Returns:
        tuple: (P, Q, logl) of the best start.
    """
    if device_obj.type == "cpu":
        G = utils.ensure_packed(G, M)
    if device_obj.type == 'cpu':
        if als_starts > 1:
            log.info(f"    Running ALS ({als_starts} starts)...")
        else:
            log.info("    Running ALS...")
    else:
        from ..model.als_gpu import ALS_gpu
        dev_target = device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj
        U, S, V = U.contiguous(), S.contiguous(), V.contiguous()
        logl_calc = utils.get_logl_calculator(device_obj)
        if als_starts > 1:
            log.info(f"    Running ALS on GPU ({device_obj}) ({als_starts} starts)...")
        else:
            log.info(f"    Running ALS on GPU ({device_obj})...")

    best = None
    for start in range(max(1, als_starts)):
        if als_starts > 1:
            log.info(f"\n    ALS start {start + 1}/{als_starts}:")
        als_seed = seed + 1000 * start
        if device_obj.type == 'cpu':
            P, Q = ALS(U, S, V, f, als_seed, M, N, K, max_als, tol_als, beta=beta_als)
            logl = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
        else:
            P, Q = ALS_gpu(U, S, V, f, als_seed, M, K, max_als, tol_als, dev_target, beta=beta_als)
            utils.clear_device_cache(device_obj)
            logl = logl_calc(G, P, Q, M, N, chunk_size, threads_per_block)
        if als_starts > 1:
            log.info(f"        Log-likelihood: {logl:.1f}")
        if best is None or logl > best[2]:
            best = (P, Q, logl)
        del P, Q
    return best


def initialize_k(G: "torch.Tensor | np.ndarray", N: int, M: int, K: int,
                  f: "np.ndarray | torch.Tensor", seed: int, power: int, tol_svd: float,
                  max_als: int, tol_als: float, chunk_size: int,
                  device_obj: "Device | Any", threads_per_block: int,
                  original: bool = False, init_original: str = 'svd',
                  em_init_steps: int = 5, beta_als: float = 0.8,
                  als_starts: int = 3) -> tuple:
    """
    Description:
    Run one initialization (SVD + ALS, or random EM) for a single K value.
    Returns the initialized P, Q matrices and the initial log-likelihood.

    Args:
        G (torch.Tensor | np.ndarray): Genotype matrix.
        N (int): Number of individuals.
        M (int): Number of SNPs.
        K (int): Number of ancestral populations.
        f (np.ndarray | torch.Tensor): Allele frequencies (None when using EM init).
        seed (int): Random seed for this initialization.
        power (int): Power iterations for Randomized SVD.
        tol_svd (float): Convergence tolerance for SVD.
        max_als (int): Maximum ALS iterations.
        tol_als (float): ALS convergence tolerance.
        chunk_size (int): Chunk size for batched operations.
        device_obj (Device | torch.device): Computation device.
        threads_per_block (int): CUDA tuning parameter.
        original (bool): If True, use original ADMIXTURE algorithm.
        init_original (str): Initialization method ('random' or 'svd').
        em_init_steps (int): Number of EM priming steps.
        beta_als (float): Momentum extrapolation factor for ALS.
        als_starts (int): ALS starts on the SVD; the best one is kept.

    Returns:
        tuple: (P, Q, logl) — initialized matrices and initial log-likelihood.
    """
    if device_obj.type == "cpu":
        G = utils.ensure_packed(G, M)
    if original and init_original == 'random':
        if device_obj.type == 'cpu':
            P, Q = initialize_em_cpu(G, seed, M, N, K, em_init_steps)
            logl = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
        else:
            P, Q = initialize_em_gpu(G, seed, M, N, K, device_obj, chunk_size,
                                     threads_per_block, em_init_steps)
            utils.clear_device_cache(device_obj)
            logl_calc = utils.get_logl_calculator(device_obj)
            logl = logl_calc(G, P, Q, M, N, chunk_size, threads_per_block)
        log.info(f"    Initial log-likelihood for K={K}: {logl:.1f}.")
        return P, Q, logl

    if device_obj.type == 'cpu':
        log.info("    Running SVD...\n")
        U, S, V = RSVD(G, N, M, f, K, seed, power, tol_svd)
    else:
        from ..model.svd_gpu import SVD_gpu
        dev_target = device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj
        log.info(f"    Running SVD on GPU ({device_obj})...\n")
        U, S, V = SVD_gpu(G, N, M, f, K, seed, power, tol_svd,
                          chunk_size, dev_target, threads_per_block)
    P, Q, logl = run_als(G, U, S, V, f, seed, M, N, K, max_als, tol_als, beta_als,
                         als_starts, device_obj, chunk_size, threads_per_block)

    log.info(f"    Initial log-likelihood for K={K}: {logl:.1f}.")
    return P, Q, logl


def train_k(G: "torch.Tensor | np.ndarray", N: int, M: int, K: int, U_max: "np.ndarray | torch.Tensor", S_max: "np.ndarray | torch.Tensor",
        V_max: "np.ndarray | torch.Tensor", f: "np.ndarray | torch.Tensor", seed: int, lr: float, beta1: float, beta2: float, reg_adam: float,
        max_iter: int, check: int, max_als: int, tol_als: float, lr_decay: float, min_lr: float, chunk_size: int, patience: int, tol_adam: float,
        device_obj: "Device | Any", threads_per_block: int, original: bool = False, rtol: float = 1e-7, Q_hist: int = 3,
        init_original: str = 'random', em_init_steps: int = 5,
        P_init: "np.ndarray | torch.Tensor | None" = None,
        Q_init: "np.ndarray | torch.Tensor | None" = None,
        q_block: int | None = None,
        beta_als: float = 0.8,
        als_starts: int = 3,
        solver: str = "brqn",
        tail_jump: float = DEFAULT_TAIL_JUMP) -> "tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor]":
    """
    Description:
    Trains ADAMIXTURE for a single K value, using pre-computed SVD results.
    Slices U, S, V to rank K, runs ALS initialisation, then Adam-EM or SQP.

    Args:
        G (torch.Tensor | np.ndarray): Genotype matrix.
        N (int): Number of individuals.
        M (int): Number of SNPs.
        K (int): Number of ancestral populations for this run.
        U_max (np.ndarray | torch.Tensor): Left singular vectors from setup (M x K_max).
        S_max (np.ndarray | torch.Tensor): Singular values from setup (K_max,).
        V_max (np.ndarray | torch.Tensor): Right singular vectors from setup (N x K_max).
        f (np.ndarray | torch.Tensor): Allele frequencies from setup.
        seed (int): Random seed.
        lr (float): Learning rate for Adam-EM.
        beta1 (float): Adam beta1.
        beta2 (float): Adam beta2.
        reg_adam (float): Adam epsilon.
        max_iter (int): Maximum Adam-EM iterations.
        check (int): Log-likelihood check frequency.
        max_als (int): Maximum ALS iterations.
        tol_als (float): ALS convergence tolerance.
        lr_decay (float): Learning rate decay factor.
        min_lr (float): Minimum learning rate.
        chunk_size (int): Chunk size for batched operations.
        patience (int): Patience for Adam-EM learning-rate decay and BR-QN convergence.
        tol_adam (float): Adam-EM convergence tolerance.
        device_obj (torch.device): Computation device.
        threads_per_block (int): CUDA threads per block.
        original (bool): If True, run original ADMIXTURE algorithm.
        rtol (float): Convergence tolerance for original ADMIXTURE.
        Q_hist (int): History depth for original ADMIXTURE.
        init_original (str): Initialization method ('random' or 'svd').
        P_init (np.ndarray | torch.Tensor | None): Pre-initialized P matrix. If
            provided with Q_init, skip the initialization phase. Defaults to None.
        Q_init (np.ndarray | torch.Tensor | None): Pre-initialized Q matrix. If
            provided with P_init, skip the initialization phase. Defaults to None.
        q_block (int | None): Q-Hessian tile size. Computed once per K in the
            outer run and reused by CV folds. If None, derived from K.
        beta_als (float): Momentum extrapolation factor for ALS.
        als_starts (int): ALS starts on the shared SVD; the best one is kept.
        solver (str): Accelerator for the original algorithm: "brqn" (ZAL quasi-Newton) or
            "sqpjump" (adaptive slow-mode jumps).
        tail_jump (float): With "brqn", once an iteration changes the log-likelihood by less
            than this fraction of it, later iterations also try a slow-mode jump and keep it
            only when it raises the log-likelihood. 0 disables the tail jumps.

    Returns:
        tuple: (P, Q) — numpy arrays on CPU, GPU tensors on CUDA/MPS.
    """
    if device_obj.type == "cpu":
        G = utils.ensure_packed(G, M)
    if P_init is not None and Q_init is not None:
        P, Q = P_init, Q_init
    else:
        U = U_max[:, :K] if U_max is not None else None
        S = S_max[:K] if S_max is not None else None
        V = V_max[:, :K] if V_max is not None else None

        if original and init_original == 'random':
            if device_obj.type == 'cpu':
                P, Q = initialize_em_cpu(G, seed, M, N, K, em_init_steps)
                logl = tools.loglikelihood_packed(G.ctypes.data, M, N, P, Q)
            else:
                P, Q = initialize_em_gpu(G, seed, M, N, K, device_obj, chunk_size, threads_per_block, em_init_steps)
                utils.clear_device_cache(device_obj)
                logl_calc = utils.get_logl_calculator(device_obj)
                logl = logl_calc(G, P, Q, M, N, chunk_size, threads_per_block)
        else:
            P, Q, logl = run_als(G, U, S, V, f, seed, M, N, K, max_als, tol_als, beta_als,
                                 als_starts, device_obj, chunk_size, threads_per_block)
        label = "Best initial log-likelihood" if als_starts > 1 else "Initial log-likelihood"
        log.info(f"\n    {label} for K={K}: {logl:.1f}.")
        del U, S, V

    if device_obj.type == 'cpu':
        if original and solver == "sqpjump":
            from ..model.sqp_jump import optimize_jump
            log.info("    SQP + slow-mode jumps running on CPU...\n")
            P, Q = optimize_jump(G, P, Q, max_iter, K, M, N, rtol, patience, q_block=q_block)
        elif original:
            log.info("    SQP + ZAL QN running on CPU...\n")
            P, Q = optimize_original(G, P, Q, max_iter, K, M, N, rtol, Q_hist, patience,
                                     q_block=q_block, jump_rtol=tail_jump)
        else:
            log.info("    Adam-EM running on CPU...\n")
            P, Q = optimize_parameters(G, P, Q, lr, beta1, beta2, reg_adam, max_iter,
                                       check, K, M, N, lr_decay, min_lr, patience, tol_adam)
    else:
        dev_target = device_obj.torch_device if hasattr(device_obj, 'torch_device') else device_obj
        if original and solver == "sqpjump":
            from ..model.sqp_jump_gpu import optimize_jump_gpu
            log.info(f"    SQP + slow-mode jumps running on GPU ({device_obj})...\n")
            P, Q = optimize_jump_gpu(G, P, Q, max_iter, K, M, N, rtol, patience,
                                     dev_target, chunk_size, threads_per_block)
        elif original:
            from ..model.br_qn_gpu import optimize_original_gpu
            log.info(f"    SQP + ZAL QN running on GPU ({device_obj})...\n")
            P, Q = optimize_original_gpu(G, P, Q, max_iter, K, M, N, rtol, Q_hist,
                                         patience, dev_target, chunk_size, threads_per_block,
                                         jump_rtol=tail_jump)
        else:
            from ..model.em_adam_gpu import optimize_parameters_gpu
            log.info(f"    Adam-EM running on GPU ({device_obj})...\n")
            P, Q = optimize_parameters_gpu(G, P, Q, lr, beta1, beta2, reg_adam, max_iter,
                                           check, K, M, N, lr_decay, min_lr, patience, tol_adam,
                                           dev_target, chunk_size, threads_per_block)
    return P, Q
