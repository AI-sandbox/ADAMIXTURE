import logging
import time

import torch

from ..src import utils

log = logging.getLogger(__name__)

def mapP(P_in: torch.Tensor) -> None:
    """
    Description:
    Clamps the P matrix values to a stable range.

    Args:
        P_in (torch.Tensor): Input frequency matrix to be updated in-place.

    Returns:
        None
    """
    P_in.clamp_(min=1e-5, max=1.0 - 1e-5)

def mapQ(Q_in: torch.Tensor) -> None:
    """
    Description:
    Clamps and normalizes the Q matrix row-wise.

    Args:
        Q_in (torch.Tensor): Input proportions matrix to be updated in-place.

    Returns:
        None
    """
    Q_in.clamp_(min=1e-5, max=1.0 - 1e-5)
    row_sums = Q_in.sum(dim=1, keepdim=True)
    Q_in.div_(row_sums)


def _cov_inverse(A: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "mps" and not utils.supports_mps_linalg():
        return torch.linalg.inv(A)
    return torch.linalg.pinv(A)


def ALS_gpu(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor, f: torch.Tensor,
            seed: int, M: int, K: int, max_iter: int, tol: float,
            device: torch.device, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    Alternating Least Squares (ALS) implementation in PyTorch using Block Principal Pivoting.
    U, S, V, f are assumed to be on the target device.

    Args:
        U (torch.Tensor): SVD U matrix.
        S (torch.Tensor): SVD singular values.
        V (torch.Tensor): SVD V matrix.
        f (torch.Tensor): Allele frequencies.
        seed (int): Random seed.
        M (int): Number of SNPs.
        K (int): Number of populations.
        max_iter (int): Maximum ALS iterations.
        tol (float): RMSE convergence tolerance.
        device (torch.device): Computation device.
        beta (float): Momentum extrapolation factor for Q.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Optimized P and Q matrices.
    """
    t0 = time.time()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    dtype = utils.get_dtype(device)
    if device.type == "mps":
        from ..src.utils_c import metal

        bvls_solver = metal.batch_bvls_bpp_mps
    else:
        bvls_solver = torch.ops.bvls_kernel.batch_bvls_bpp_cuda

    # The products below are skinny (inner or outer dimension K or the SVD rank) and
    # cuBLAS float64 runs them at a small fraction of the GPU (0.3-0.5 ms each at
    # 10k x 100k on a consumer GPU, 6-17x slower than float32). On CUDA they run in
    # float32 (as on MPS); P, Q and the BVLS solves stay in `dtype`.
    mdt = torch.float32 if device.type == "cuda" else dtype

    def mm(t: torch.Tensor) -> torch.Tensor:
        return t.to(mdt)

    Z = (U * S).to(mdt)
    V = torch.as_tensor(V, device=device).to(mdt)
    V_T = V.T
    f_work = f.to(dtype)
    f_m = f_work.to(mdt)

    # Fisher information curvature weights: w2 = 1 / clamp(f * (1 - f), min=1e-3)
    w2 = 1.0 / torch.clamp(f_work * (1.0 - f_work), min=1e-3)
    w2 = w2 / torch.mean(w2)
    w2_m = w2.to(mdt).unsqueeze(1)
    Z_w2_T = (Z * w2_m).T
    f_w2 = (f_m * w2_m.squeeze(1)).reshape(1, -1)

    # Init P
    P = torch.rand((M, K), dtype=dtype, generator=gen, device=device)
    mapP(P)

    # Initial Q with Fisher weighting
    A_cov_P = P.T @ (w2.unsqueeze(1) * P)
    I_p = mm(P @ _cov_inverse(A_cov_P, device))
    Q = (0.5 * (V @ (Z_w2_T @ I_p)) + (f_w2 @ I_p)).to(dtype)

    mapQ(Q)
    Q_prev = Q.clone()

    # On CUDA the convergence test is read one iteration late: iteration i + 1 is queued
    # before the host waits for iteration i's RMSE (copied into pinned memory), so the GPU
    # does not idle while Python launches the next iteration. If iteration i converged,
    # its P and Q are returned and the extra iteration is discarded, so the result and
    # the stopping iteration are the same as with an immediate check.
    lagged = device.type == "cuda"
    if lagged:
        rmse_host = torch.empty(2, dtype=dtype, pin_memory=True)
        rmse_ready = [torch.cuda.Event(), torch.cuda.Event()]
    pending = None  # slot of the iteration whose RMSE is still in flight

    for i in range(max_iter):
        if beta > 0.0 and i > 0:
            Q_extrap = Q + beta * (Q - Q_prev)
            mapQ(Q_extrap)
            Q_use = Q_extrap
        else:
            Q_use = Q

        # UPDATE P
        Q_m = mm(Q_use)
        A_cov_Q = (Q_m.T @ Q_m).to(dtype)
        B_target_P = (0.5 * (Z @ (V_T @ Q_m)) + torch.outer(f_m, Q_m.sum(dim=0))).to(dtype)

        P_next = bvls_solver(A_cov_Q, B_target_P, 0.0, 1.0)
        mapP(P_next)

        # UPDATE Q (weighted by Fisher curvature)
        P_m = mm(P_next)
        A_cov_P = (P_m.T @ (w2_m * P_m)).to(dtype)
        B_target_Q = (0.5 * (V @ (Z_w2_T @ P_m)) + (f_w2 @ P_m)).to(dtype)

        Q_next = bvls_solver(A_cov_P, B_target_Q, 0.0, 1.0)
        mapQ(Q_next)

        rmse_error = torch.sqrt(torch.mean((Q_next - Q)**2))
        if not lagged:
            Q_prev, Q, P = Q, Q_next, P_next
            if rmse_error < tol:
                log.info(f"        Convergence reached in iteration {i+1}.")
                break
            continue

        slot = i % 2
        rmse_host[slot:slot + 1].copy_(rmse_error.reshape(1), non_blocking=True)
        rmse_ready[slot].record()
        if pending is not None:
            rmse_ready[pending].synchronize()
            if rmse_host[pending].item() < tol:
                # iteration i (0-based i - 1) converged; P, Q still hold its result
                log.info(f"        Convergence reached in iteration {i}.")
                pending = None
                break
        Q_prev, Q, P = Q, Q_next, P_next
        pending = slot
    if pending is not None:
        rmse_ready[pending].synchronize()
        if rmse_host[pending].item() < tol:
            log.info(f"        Convergence reached in iteration {max_iter}.")

    total_time = time.time() - t0
    log.info(f"        Total ALS time={total_time:.3f}s")
    return P, Q
