# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cython.parallel import parallel, prange
from libc.math cimport fabs, sqrt
from libc.stdint cimport uint8_t
from libc.stdlib cimport calloc, malloc, free
cimport openmp as omp

import numpy as np

cdef extern from "blas_helper.h" nogil:
    int adm_blas_begin_single_thread()
    void adm_blas_end_single_thread(int prev)
    void adm_dgemm_nn(int M, int N, int K, double alpha,
                      const double* A, int lda,
                      const double* B, int ldb,
                      double beta, double* C, int ldc)
    void adm_dgemm_tn(int M, int N, int K, double alpha,
                      const double* A, int lda,
                      const double* B, int ldb,
                      double beta, double* C, int ldc)

cdef enum:
    ALS_MAX_TILE = 256


cdef inline int _als_tile_size(int rows, int n_threads) noexcept nogil:
    cdef int t = (rows + 2 * n_threads - 1) // (2 * n_threads)
    if t < 32:
        t = 32
    elif t > ALS_MAX_TILE:
        t = ALS_MAX_TILE
    return t


# Solve linear system for variable subset
cdef int solve_subset_ptr(const double* A, const double* b, double* x, int* F, int K, double* aug, int* map_idx) noexcept nogil:
    """
    Description:
    Solves a linear system Ax = b for a subset of variables using Cholesky (LL^T) decomposition.
    Exploits symmetry and positive definiteness of covariance submatrices without pivot searching.

    Args:
        A (const double*): Full covariance matrix (K x K).
        b (const double*): Full target vector (K).
        x (double*): Output vector for solution (K).
        F (int*): Mask indicator of Free (1) vs Fixed (0) variables.
        K (int): Total number of variables.
        aug (double*): Buffer for Cholesky L matrix, forward solve y, and inv_d (K * (K + 2)).
        map_idx (int*): Buffer for mapping indices of free variables.

    Returns:
        int: Number of free variables n if successful, or -1 if matrix was singular/not positive definite.
    """
    cdef int n = 0, i, j, k
    cdef double s, d, inv_dj
    cdef double* L = aug
    cdef double* y
    cdef double* inv_d

    for i in range(K):
        if F[i] == 1:
            map_idx[n] = i
            n += 1

    if n == 0:
        return 0

    y = &aug[n * n]
    inv_d = &y[n]

    # Cholesky factorization: A_sub = L L^T (lower triangular)
    for j in range(n):
        s = 0.0
        for k in range(j):
            s += L[j * n + k] * L[j * n + k]
        d = A[map_idx[j] * K + map_idx[j]] - s
        if d <= 1e-14:
            return -1
        d = sqrt(d)
        L[j * n + j] = d
        inv_dj = 1.0 / d
        inv_d[j] = inv_dj
        for i in range(j + 1, n):
            s = 0.0
            for k in range(j):
                s += L[i * n + k] * L[j * n + k]
            L[i * n + j] = (A[map_idx[i] * K + map_idx[j]] - s) * inv_dj

    # Forward substitution: L y = b_sub
    for i in range(n):
        s = 0.0
        for k in range(i):
            s += L[i * n + k] * y[k]
        y[i] = (b[map_idx[i]] - s) * inv_d[i]

    # Backward substitution: L^T x_sub = y
    for i in range(n - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, n):
            s += L[k * n + i] * x[map_idx[k]]
        x[map_idx[i]] = (y[i] - s) * inv_d[i]

    return n


# Exact NNLS using Block Principal Pivoting with Murty anti-cycling rule
cdef void _exact_nnls_bpp_x0_ptr(const double* A, const double* b, const double* x0, double* x,
                                 int K, double* aug, int* map_idx, int* F, int* flip_F) noexcept nogil:
    """
    Computes Exact Non-Negative Least Squares (NNLS) solution using Block Principal Pivoting
    with Murty's single-index fallback to guarantee finite termination on degenerate problems.
    `x0` is the precomputed unconstrained solution `A_inv @ b`.
    """
    cdef int i, j, idx, iter_count, max_it, n_free
    cdef int n_infeas, n_infeas_best, stall, last_infeas
    cdef bint all_nonneg = True
    cdef double acc
    cdef const double* row_A

    # Iteration 0: Analytical unconstrained solution x0 = A_inv @ b
    for i in range(K):
        acc = x0[i]
        if acc < -1e-8:
            F[i] = 0
            x[i] = 0.0
            all_nonneg = False
        else:
            F[i] = 1
            x[i] = acc

    # Fast-path: if all components >= 0, KKT conditions are satisfied (global optimum)
    if all_nonneg:
        return

    max_it = 2 * K + 10
    if max_it < 50:
        max_it = 50
    n_infeas_best = K + 1
    stall = 0
    n_infeas = 1

    for iter_count in range(1, max_it):
        for i in range(K):
            if F[i] == 0:
                x[i] = 0.0

        n_free = solve_subset_ptr(A, b, x, F, K, aug, map_idx)
        if n_free < 0:
            break

        n_infeas = 0
        last_infeas = -1
        for i in range(K):
            flip_F[i] = F[i]
            if F[i] == 1:
                if x[i] < -1e-8:
                    flip_F[i] = 0
                    n_infeas += 1
                    last_infeas = i
            else:
                row_A = A + i * K
                acc = -b[i]
                for idx in range(n_free):
                    j = map_idx[idx]
                    acc += row_A[j] * x[j]
                if acc < -1e-8:
                    flip_F[i] = 1
                    n_infeas += 1
                    last_infeas = i

        if n_infeas == 0:
            break

        if n_infeas < n_infeas_best:
            n_infeas_best = n_infeas
            stall = 0
        else:
            stall += 1

        if stall <= 2:
            for i in range(K):
                F[i] = flip_F[i]
        else:
            F[last_infeas] = flip_F[last_infeas]

    if n_infeas != 0:
        for i in range(K):
            if x[i] < 0.0:
                x[i] = 0.0


# Exact BVLS using Block Principal Pivoting with Murty anti-cycling rule
cdef void _exact_bvls_bpp_x0_ptr(const double* A, const double* b, const double* x0, double* x,
                                 int K, double* aug, int* map_idx, int* F, int* U,
                                 int* fixed_idx, int* flip_F, int* flip_U,
                                 double* b_subset, double lower, double upper) noexcept nogil:
    """
    Computes Exact Bounded Variable Least Squares (BVLS) solution using Block Principal Pivoting
    with Murty's single-index fallback to guarantee finite termination on degenerate problems.
    `x0` is the precomputed unconstrained solution `A_inv @ b`.
    """
    cdef int i, j, idx, iter_count, max_it, n_nz_fixed
    cdef int n_infeas, n_infeas_best, stall, last_infeas
    cdef bint changed = False
    cdef double acc, xj
    cdef const double* b_solve
    cdef const double* row_A

    # Iteration 0: Analytical unconstrained solution x0 = A_inv @ b
    for i in range(K):
        acc = x0[i]
        if acc < lower - 1e-8:
            F[i] = 0
            U[i] = 0
            x[i] = lower
            changed = True
        elif acc > upper + 1e-8:
            F[i] = 0
            U[i] = 1
            x[i] = upper
            changed = True
        else:
            F[i] = 1
            U[i] = 0
            x[i] = acc

    # Fast-path: If all variables are within bounds, x is the unconstrained minimizer (optimal).
    if not changed:
        return

    max_it = 2 * K + 10
    if max_it < 50:
        max_it = 50
    n_infeas_best = K + 1
    stall = 0
    n_infeas = 1

    for iter_count in range(1, max_it):
        n_nz_fixed = 0
        for j in range(K):
            if F[j] == 0:
                xj = upper if U[j] == 1 else lower
                x[j] = xj
                if xj != 0.0:
                    fixed_idx[n_nz_fixed] = j
                    n_nz_fixed += 1

        if n_nz_fixed == 0:
            b_solve = b
        else:
            for i in range(K):
                if F[i] == 1:
                    acc = b[i]
                    row_A = A + i * K
                    for idx in range(n_nz_fixed):
                        j = fixed_idx[idx]
                        acc -= row_A[j] * x[j]
                    b_subset[i] = acc
            b_solve = b_subset

        if solve_subset_ptr(A, b_solve, x, F, K, aug, map_idx) < 0:
            break

        n_infeas = 0
        last_infeas = -1
        for i in range(K):
            flip_F[i] = F[i]
            flip_U[i] = U[i]
            if F[i] == 1:
                if x[i] < lower - 1e-8:
                    flip_F[i] = 0
                    flip_U[i] = 0
                    n_infeas += 1
                    last_infeas = i
                elif x[i] > upper + 1e-8:
                    flip_F[i] = 0
                    flip_U[i] = 1
                    n_infeas += 1
                    last_infeas = i
            else:
                row_A = A + i * K
                acc = -b[i]
                for j in range(K):
                    acc += row_A[j] * x[j]
                if U[i] == 0:
                    if acc < -1e-8:
                        flip_F[i] = 1
                        flip_U[i] = 0
                        n_infeas += 1
                        last_infeas = i
                else:
                    if acc > 1e-8:
                        flip_F[i] = 1
                        flip_U[i] = 0
                        n_infeas += 1
                        last_infeas = i

        if n_infeas == 0:
            break

        if n_infeas < n_infeas_best:
            n_infeas_best = n_infeas
            stall = 0
        else:
            stall += 1

        if stall <= 2:
            for i in range(K):
                F[i] = flip_F[i]
                U[i] = flip_U[i]
        else:
            F[last_infeas] = flip_F[last_infeas]
            U[last_infeas] = flip_U[last_infeas]

    if n_infeas != 0:
        for i in range(K):
            if x[i] < lower:
                x[i] = lower
            elif x[i] > upper:
                x[i] = upper


# Batch NNLS solver
cpdef void batch_nnls_bpp(double[:, ::1] A_cov, double[:, ::1] B_target, double[:, ::1] Out_mat):
    """
    Description:
    Solves NNLS for a batch of target vectors against a single covariance matrix.
    Parallelized across targets with tiled BLAS unconstrained warm-start.

    Args:
        A_cov (double[:, ::1]): Single covariance matrix (K x K).
        B_target (double[:, ::1]): Batch of target vectors (M x K).
        Out_mat (double[:, ::1]): Matrix to store solutions (M x K).

    Returns:
        None
    """
    cdef int M = B_target.shape[0]
    cdef int K = A_cov.shape[0]
    if M <= 0 or K <= 0:
        return

    cdef int n_threads = omp.omp_get_max_threads()
    if n_threads < 1:
        n_threads = 1
    cdef int tile_sz = _als_tile_size(M, n_threads)
    cdef int n_tiles = (M + tile_sz - 1) // tile_sz
    cdef int tile, i0, nc, r, prev_blas
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    cdef bint ok
    cdef const double* A_ptr = &A_cov[0, 0]
    cdef double[:, ::1] A_inv_T = np.ascontiguousarray(np.linalg.pinv(A_cov).T, dtype=np.float64)
    cdef const double* A_inv_T_ptr = &A_inv_T[0, 0]

    cdef void* ws
    cdef double* aug
    cdef double* X0_tile
    cdef int* map_idx
    cdef int* F
    cdef int* flip_F
    cdef size_t n_dbl = <size_t>K * (K + 2) + <size_t>tile_sz * K
    cdef size_t ws_bytes = n_dbl * sizeof(double) + <size_t>3 * K * sizeof(int)

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel(num_threads=n_threads):
            ws = malloc(ws_bytes)
            ok = (ws != NULL)
            if not ok:
                err_ptr[0] = 1
                aug = NULL
                X0_tile = NULL
                map_idx = NULL
                F = NULL
                flip_F = NULL
            else:
                aug = <double*>ws
                X0_tile = aug + <size_t>K * (K + 2)
                map_idx = <int*>(aug + n_dbl)
                F = map_idx + K
                flip_F = F + K

            for tile in prange(n_tiles, schedule='static'):
                if ok:
                    i0 = tile * tile_sz
                    nc = M - i0
                    if nc > tile_sz:
                        nc = tile_sz
                    adm_dgemm_nn(nc, K, K, 1.0, &B_target[i0, 0], K, A_inv_T_ptr, K, 0.0, X0_tile, K)
                    for r in range(nc):
                        _exact_nnls_bpp_x0_ptr(
                            A_ptr, &B_target[i0 + r, 0], X0_tile + <size_t>r * K,
                            &Out_mat[i0 + r, 0], K, aug, map_idx, F, flip_F,
                        )

            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)
    if alloc_err:
        raise MemoryError("Out of memory allocating NNLS thread workspace")


# Batch BVLS solver
cpdef void batch_bvls_bpp(double[:, ::1] A_cov, double[:, ::1] B_target, double[:, ::1] Out_mat, double lower, double upper):
    """
    Description:
    Solves BVLS for a batch of target vectors against a single covariance matrix.
    Parallelized across targets with tiled BLAS unconstrained warm-start.

    Args:
        A_cov (double[:, ::1]): Single covariance matrix (K x K).
        B_target (double[:, ::1]): Batch of target vectors (M x K).
        Out_mat (double[:, ::1]): Matrix to store solutions (M x K).
        lower (double): Lower bound for all variables.
        upper (double): Upper bound for all variables.

    Returns:
        None
    """
    cdef int M = B_target.shape[0]
    cdef int K = A_cov.shape[0]
    if M <= 0 or K <= 0:
        return

    cdef int n_threads = omp.omp_get_max_threads()
    if n_threads < 1:
        n_threads = 1
    cdef int tile_sz = _als_tile_size(M, n_threads)
    cdef int n_tiles = (M + tile_sz - 1) // tile_sz
    cdef int tile, i0, nc, r, prev_blas
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    cdef bint ok
    cdef const double* A_ptr = &A_cov[0, 0]
    cdef double[:, ::1] A_inv_T = np.ascontiguousarray(np.linalg.pinv(A_cov).T, dtype=np.float64)
    cdef const double* A_inv_T_ptr = &A_inv_T[0, 0]

    cdef void* ws
    cdef double* aug
    cdef double* b_subset
    cdef double* X0_tile
    cdef int* map_idx
    cdef int* F
    cdef int* U
    cdef int* fixed_idx
    cdef int* flip_F
    cdef int* flip_U
    cdef size_t n_dbl = <size_t>K * (K + 3) + <size_t>tile_sz * K
    cdef size_t ws_bytes = n_dbl * sizeof(double) + <size_t>6 * K * sizeof(int)

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel(num_threads=n_threads):
            ws = malloc(ws_bytes)
            ok = (ws != NULL)
            if not ok:
                err_ptr[0] = 1
                aug = NULL
                b_subset = NULL
                X0_tile = NULL
                map_idx = NULL
                F = NULL
                U = NULL
                fixed_idx = NULL
                flip_F = NULL
                flip_U = NULL
            else:
                aug = <double*>ws
                b_subset = aug + <size_t>K * (K + 2)
                X0_tile = b_subset + K
                map_idx = <int*>(aug + n_dbl)
                F = map_idx + K
                U = F + K
                fixed_idx = U + K
                flip_F = fixed_idx + K
                flip_U = flip_F + K

            for tile in prange(n_tiles, schedule='static'):
                if ok:
                    i0 = tile * tile_sz
                    nc = M - i0
                    if nc > tile_sz:
                        nc = tile_sz
                    adm_dgemm_nn(nc, K, K, 1.0, &B_target[i0, 0], K, A_inv_T_ptr, K, 0.0, X0_tile, K)
                    for r in range(nc):
                        _exact_bvls_bpp_x0_ptr(
                            A_ptr, &B_target[i0 + r, 0], X0_tile + <size_t>r * K,
                            &Out_mat[i0 + r, 0], K, aug, map_idx, F, U,
                            fixed_idx, flip_F, flip_U, b_subset, lower, upper,
                        )

            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)
    if alloc_err:
        raise MemoryError("Out of memory allocating BVLS thread workspace")


cpdef void batch_cholesky_solve(double[:, :, ::1] A_stack, double[:, ::1] B_target,
                               double[:, ::1] X_out, uint8_t[::1] failed):
    """
    Description:
    Solves A_stack[i] x = B_target[i] for every i by Cholesky factorisation, in parallel.
    Where A_stack[i] is not numerically positive definite (a pivot below 1e-12 times
    its largest diagonal entry), failed[i] is set to 1 and X_out[i] is left undefined;
    the caller solves those rows another way (pseudo-inverse).

    Args:
        A_stack (double[:, :, ::1]): Symmetric matrices (M x K x K).
        B_target (double[:, ::1]): Right-hand sides (M x K).
        X_out (double[:, ::1]): Solutions (M x K).
        failed (uint8_t[::1]): Output flags (M).

    Returns:
        None
    """
    cdef int M = B_target.shape[0]
    cdef int K = B_target.shape[1]
    if M <= 0 or K <= 0:
        return
    cdef int r, i, j, k
    cdef double s, dmax, tol
    cdef double* L
    cdef double* A
    cdef double* x
    cdef bint ok, pd
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    with nogil, parallel():
        L = <double*>malloc(<size_t>K * K * sizeof(double))
        ok = (L != NULL)
        if not ok:
            err_ptr[0] = 1
        for r in prange(M, schedule='static'):
            if ok:
                A = &A_stack[r, 0, 0]
                x = &X_out[r, 0]
                dmax = 0.0
                for i in range(K):
                    if A[i * K + i] > dmax:
                        dmax = A[i * K + i]
                tol = 1e-12 * dmax
                pd = dmax > 0.0
                # L L^T = A (lower triangle of L)
                for j in range(K):
                    if pd:
                        s = A[j * K + j]
                        for k in range(j):
                            s = s - L[j * K + k] * L[j * K + k]
                        if s <= tol:
                            pd = False
                        else:
                            L[j * K + j] = sqrt(s)
                            for i in range(j + 1, K):
                                s = A[i * K + j]
                                for k in range(j):
                                    s = s - L[i * K + k] * L[j * K + k]
                                L[i * K + j] = s / L[j * K + j]
                if not pd:
                    failed[r] = 1
                else:
                    failed[r] = 0
                    for i in range(K):  # L y = b
                        s = B_target[r, i]
                        for k in range(i):
                            s = s - L[i * K + k] * x[k]
                        x[i] = s / L[i * K + i]
                    for i in range(K - 1, -1, -1):  # L^T x = y
                        s = x[i]
                        for k in range(i + 1, K):
                            s = s - L[k * K + i] * x[k]
                        x[i] = s / L[i * K + i]
        free(L)
    if alloc_err:
        raise MemoryError("Out of memory allocating Cholesky workspace")


cpdef void batch_bvls_bpp_per_sample(double[:, :, ::1] A_stack, double[:, ::1] B_target,
                                     double[:, ::1] X0, double[:, ::1] Out_mat,
                                     double lower, double upper):
    """
    Description:
    Solves BVLS for a batch of target vectors, each against its own covariance matrix
    (as batch_bvls_bpp, which shares one matrix across the batch).

    Args:
        A_stack (double[:, :, ::1]): Covariance matrices (M x K x K), one per target.
        B_target (double[:, ::1]): Batch of target vectors (M x K).
        X0 (double[:, ::1]): Unconstrained solutions A_stack[i]^+ B_target[i] (M x K).
        Out_mat (double[:, ::1]): Matrix to store solutions (M x K).
        lower (double): Lower bound for all variables.
        upper (double): Upper bound for all variables.

    Returns:
        None
    """
    cdef int M = B_target.shape[0]
    cdef int K = B_target.shape[1]
    if M <= 0 or K <= 0:
        return

    cdef int n_threads = omp.omp_get_max_threads()
    if n_threads < 1:
        n_threads = 1
    cdef int r, prev_blas
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    cdef bint ok
    cdef void* ws
    cdef double* aug
    cdef double* b_subset
    cdef int* map_idx
    cdef int* F
    cdef int* U
    cdef int* fixed_idx
    cdef int* flip_F
    cdef int* flip_U
    cdef size_t n_dbl = <size_t>K * (K + 3)
    cdef size_t ws_bytes = n_dbl * sizeof(double) + <size_t>6 * K * sizeof(int)

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel(num_threads=n_threads):
            ws = malloc(ws_bytes)
            ok = (ws != NULL)
            if not ok:
                err_ptr[0] = 1
                aug = NULL
                b_subset = NULL
                map_idx = NULL
                F = NULL
                U = NULL
                fixed_idx = NULL
                flip_F = NULL
                flip_U = NULL
            else:
                aug = <double*>ws
                b_subset = aug + <size_t>K * (K + 2)
                map_idx = <int*>(aug + n_dbl)
                F = map_idx + K
                U = F + K
                fixed_idx = U + K
                flip_F = fixed_idx + K
                flip_U = flip_F + K

            for r in prange(M, schedule='static'):
                if ok:
                    _exact_bvls_bpp_x0_ptr(
                        &A_stack[r, 0, 0], &B_target[r, 0], &X0[r, 0],
                        &Out_mat[r, 0], K, aug, map_idx, F, U,
                        fixed_idx, flip_F, flip_U, b_subset, lower, upper,
                    )

            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)
    if alloc_err:
        raise MemoryError("Out of memory allocating BVLS thread workspace")


# ---------------------------------------------------------------- fused ALS
cdef inline void _als_norm_row(double* q, int K) noexcept nogil:
    """Clip to [1e-5, 1 - 1e-5] and normalise to sum 1 (as tools.mapQ_d)."""
    cdef int k
    cdef double t = 0.0, v
    for k in range(K):
        v = q[k]
        if v < 1e-5:
            v = 1e-5
        elif v > 1.0 - 1e-5:
            v = 1.0 - 1e-5
        q[k] = v
        t += v
    t = 1.0 / t
    for k in range(K):
        q[k] *= t


cpdef void als_p_step(double[:, ::1] A_cov, const double[:, ::1] C, const double[:, ::1] Z,
                      const double[::1] w2, double[:, ::1] P,
                      double[:, ::1] PtWP, double[:, ::1] ZtWP, double lower, double upper):
    """
    Fused ALS P half-step over all SNPs j:
        P[j] = clip(bvls(A_cov, Z[j] @ C), 1e-5, 1 - 1e-5)
    and the Q half-step statistics PtWP = P^T diag(w2) P, ZtWP = Z^T diag(w2) P.
    Uses tiled BLAS DGEMM for B = Z @ C, X0 = B @ A_inv^T, PtWP, and ZtWP.
    """
    cdef:
        int M = P.shape[0]
        int K = P.shape[1]
        int L = Z.shape[1]
    if M <= 0 or K <= 0:
        return

    cdef:
        int n_threads = omp.omp_get_max_threads()
        int tile_sz, n_tiles, tile, j0, nc, r, j, k, l, t, tid, prev_blas
        int alloc_err = 0
        int* err_ptr = &alloc_err
        size_t acc_stride = <size_t>K * K + <size_t>L * K
        size_t n_dbl, ws_bytes
        double[:, ::1] A_inv_T = np.ascontiguousarray(np.linalg.pinv(A_cov).T, dtype=np.float64)
        const double* A_ptr = &A_cov[0, 0]
        const double* A_inv_T_ptr = &A_inv_T[0, 0]
        const double* C_ptr = &C[0, 0]
        double* acc_all
        double* acc
        void* ws
        double* aug
        double* b_subset
        double* B_tile
        double* X0_tile
        double* WP_tile
        int* map_idx
        int* F
        int* U
        int* fixed_idx
        int* flip_F
        int* flip_U
        double* p
        double* wp
        double v, wj

    if n_threads < 1:
        n_threads = 1
    tile_sz = _als_tile_size(M, n_threads)
    n_tiles = (M + tile_sz - 1) // tile_sz
    n_dbl = <size_t>K * (K + 3) + <size_t>3 * tile_sz * K
    ws_bytes = n_dbl * sizeof(double) + <size_t>6 * K * sizeof(int)

    acc_all = <double*>calloc(<size_t>n_threads * acc_stride, sizeof(double))
    if acc_all == NULL:
        raise MemoryError("als_p_step")

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel(num_threads=n_threads):
            tid = omp.omp_get_thread_num()
            acc = acc_all + <size_t>tid * acc_stride
            ws = malloc(ws_bytes)
            if ws == NULL:
                err_ptr[0] = 1
                aug = NULL
                b_subset = NULL
                B_tile = NULL
                X0_tile = NULL
                WP_tile = NULL
                map_idx = NULL
                F = NULL
                U = NULL
                fixed_idx = NULL
                flip_F = NULL
                flip_U = NULL
            else:
                aug = <double*>ws
                b_subset = aug + <size_t>K * (K + 2)
                B_tile = b_subset + K
                X0_tile = B_tile + <size_t>tile_sz * K
                WP_tile = X0_tile + <size_t>tile_sz * K
                map_idx = <int*>(aug + n_dbl)
                F = map_idx + K
                U = F + K
                fixed_idx = U + K
                flip_F = fixed_idx + K
                flip_U = flip_F + K

            for tile in prange(n_tiles, schedule='static'):
                if ws != NULL:
                    j0 = tile * tile_sz
                    nc = M - j0
                    if nc > tile_sz:
                        nc = tile_sz
                    adm_dgemm_nn(nc, K, L, 1.0, &Z[j0, 0], L, C_ptr, K, 0.0, B_tile, K)
                    adm_dgemm_nn(nc, K, K, 1.0, B_tile, K, A_inv_T_ptr, K, 0.0, X0_tile, K)
                    for r in range(nc):
                        j = j0 + r
                        p = &P[j, 0]
                        _exact_bvls_bpp_x0_ptr(
                            A_ptr, B_tile + <size_t>r * K, X0_tile + <size_t>r * K,
                            p, K, aug, map_idx, F, U,
                            fixed_idx, flip_F, flip_U, b_subset, lower, upper,
                        )
                        wj = w2[j]
                        wp = WP_tile + <size_t>r * K
                        for k in range(K):
                            v = p[k]
                            if v < 1e-5:
                                v = 1e-5
                            elif v > 1.0 - 1e-5:
                                v = 1.0 - 1e-5
                            p[k] = v
                            wp[k] = v * wj
                    adm_dgemm_tn(K, K, nc, 1.0, &P[j0, 0], K, WP_tile, K, 1.0, acc, K)
                    adm_dgemm_tn(L, K, nc, 1.0, &Z[j0, 0], L, WP_tile, K, 1.0, acc + <size_t>K * K, K)
            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)

    if alloc_err:
        free(acc_all)
        raise MemoryError("Out of memory allocating ALS thread workspace")

    for l in range(K):
        for k in range(l, K):
            v = 0.0
            for t in range(n_threads):
                v += 0.5 * (
                    acc_all[<size_t>t * acc_stride + l * K + k]
                    + acc_all[<size_t>t * acc_stride + k * K + l]
                )
            PtWP[l, k] = v
            PtWP[k, l] = v
    for l in range(L):
        for k in range(K):
            v = 0.0
            for t in range(n_threads):
                v += acc_all[<size_t>t * acc_stride + <size_t>K * K + l * K + k]
            ZtWP[l, k] = v
    free(acc_all)


cpdef double als_q_step(double[:, ::1] A_cov, const double[:, ::1] D, const double[:, ::1] Va,
                        const double[:, ::1] Q, double[:, ::1] Qn, double[:, ::1] Qx,
                        double beta, double[:, ::1] QtQ, double[:, ::1] VtQ,
                        double lower, double upper):
    """
    Fused ALS Q half-step over all individuals i:
        Qn[i] = norm(bvls(A_cov, Va[i] @ D))
    then the next P half-step's input Qx[i] = norm(Qn[i] + beta (Qn[i] - Q[i]))
    (Qn itself when beta <= 0) with its statistics QtQ = Qx^T Qx and VtQ = Va^T Qx.
    Uses tiled BLAS DGEMM for B = Va @ D, X0 = B @ A_inv^T, QtQ, and VtQ.
    Returns rmse(Qn, Q).
    """
    cdef:
        int N = Q.shape[0]
        int K = Q.shape[1]
        int L = Va.shape[1]
    if N <= 0 or K <= 0:
        return 0.0

    cdef:
        int n_threads = omp.omp_get_max_threads()
        int tile_sz, n_tiles, tile, i0, nc, r, i, k, l, t, tid, prev_blas
        int alloc_err = 0
        int* err_ptr = &alloc_err
        size_t acc_stride = <size_t>K * K + <size_t>L * K + 1
        size_t n_dbl, ws_bytes
        double[:, ::1] A_inv_T = np.ascontiguousarray(np.linalg.pinv(A_cov).T, dtype=np.float64)
        const double* A_ptr = &A_cov[0, 0]
        const double* A_inv_T_ptr = &A_inv_T[0, 0]
        const double* D_ptr = &D[0, 0]
        double* acc_all
        double* acc
        void* ws
        double* aug
        double* b_subset
        double* B_tile
        double* X0_tile
        int* map_idx
        int* F
        int* U
        int* fixed_idx
        int* flip_F
        int* flip_U
        double* qn
        double* qx
        const double* q
        double v, d, sq_tile, sq = 0.0
        bint extrap = beta > 0.0

    if n_threads < 1:
        n_threads = 1
    tile_sz = _als_tile_size(N, n_threads)
    n_tiles = (N + tile_sz - 1) // tile_sz
    n_dbl = <size_t>K * (K + 3) + <size_t>2 * tile_sz * K
    ws_bytes = n_dbl * sizeof(double) + <size_t>6 * K * sizeof(int)

    acc_all = <double*>calloc(<size_t>n_threads * acc_stride, sizeof(double))
    if acc_all == NULL:
        raise MemoryError("als_q_step")

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel(num_threads=n_threads):
            tid = omp.omp_get_thread_num()
            acc = acc_all + <size_t>tid * acc_stride
            ws = malloc(ws_bytes)
            if ws == NULL:
                err_ptr[0] = 1
                aug = NULL
                b_subset = NULL
                B_tile = NULL
                X0_tile = NULL
                map_idx = NULL
                F = NULL
                U = NULL
                fixed_idx = NULL
                flip_F = NULL
                flip_U = NULL
            else:
                aug = <double*>ws
                b_subset = aug + <size_t>K * (K + 2)
                B_tile = b_subset + K
                X0_tile = B_tile + <size_t>tile_sz * K
                map_idx = <int*>(aug + n_dbl)
                F = map_idx + K
                U = F + K
                fixed_idx = U + K
                flip_F = fixed_idx + K
                flip_U = flip_F + K

            for tile in prange(n_tiles, schedule='static'):
                if ws != NULL:
                    i0 = tile * tile_sz
                    nc = N - i0
                    if nc > tile_sz:
                        nc = tile_sz
                    adm_dgemm_nn(nc, K, L, 1.0, &Va[i0, 0], L, D_ptr, K, 0.0, B_tile, K)
                    adm_dgemm_nn(nc, K, K, 1.0, B_tile, K, A_inv_T_ptr, K, 0.0, X0_tile, K)
                    sq_tile = 0.0
                    for r in range(nc):
                        i = i0 + r
                        q = &Q[i, 0]
                        qn = &Qn[i, 0]
                        qx = &Qx[i, 0]
                        _exact_bvls_bpp_x0_ptr(
                            A_ptr, B_tile + <size_t>r * K, X0_tile + <size_t>r * K,
                            qn, K, aug, map_idx, F, U,
                            fixed_idx, flip_F, flip_U, b_subset, lower, upper,
                        )
                        _als_norm_row(qn, K)
                        for k in range(K):
                            d = qn[k] - q[k]
                            sq_tile += d * d
                            if extrap:
                                qx[k] = qn[k] + beta * d
                            else:
                                qx[k] = qn[k]
                        if extrap:
                            _als_norm_row(qx, K)
                    acc[acc_stride - 1] += sq_tile
                    adm_dgemm_tn(K, K, nc, 1.0, &Qx[i0, 0], K, &Qx[i0, 0], K, 1.0, acc, K)
                    adm_dgemm_tn(L, K, nc, 1.0, &Va[i0, 0], L, &Qx[i0, 0], K, 1.0, acc + <size_t>K * K, K)
            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)

    if alloc_err:
        free(acc_all)
        raise MemoryError("Out of memory allocating ALS thread workspace")

    for l in range(K):
        for k in range(l, K):
            v = 0.0
            for t in range(n_threads):
                v += 0.5 * (
                    acc_all[<size_t>t * acc_stride + l * K + k]
                    + acc_all[<size_t>t * acc_stride + k * K + l]
                )
            QtQ[l, k] = v
            QtQ[k, l] = v
    for l in range(L):
        for k in range(K):
            v = 0.0
            for t in range(n_threads):
                v += acc_all[<size_t>t * acc_stride + <size_t>K * K + l * K + k]
            VtQ[l, k] = v
    for t in range(n_threads):
        sq += acc_all[<size_t>t * acc_stride + acc_stride - 1]
    free(acc_all)
    return sqrt(sq / (<double>N * K))
