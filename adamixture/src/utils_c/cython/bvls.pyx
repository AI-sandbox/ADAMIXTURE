# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cython.parallel import parallel, prange
from libc.math cimport fabs, sqrt
from libc.stdlib cimport calloc, malloc, free
cimport openmp as omp

import numpy as np

# The fused ALS half-steps are plain C (no AVX2 needed), so they are on for every
# build unless ADAMIXTURE_CPU_FAST=0.
_FAST_ENV = __import__("os").environ.get("ADAMIXTURE_CPU_FAST", "1") != "0"
cdef bint _use_fast = _FAST_ENV


cpdef bint fast_enabled():
    return _use_fast


cpdef void set_fast(bint enabled):
    """Selects the fused ALS half-steps (default) or the original NumPy loop."""
    global _use_fast
    _use_fast = enabled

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
        aug (double*): Buffer for Cholesky L matrix and forward solve y (K * (K+1)).
        map_idx (int*): Buffer for mapping indices of free variables.

    Returns:
        int: Number of free variables n if successful, or -1 if matrix was singular/not positive definite.
    """
    cdef int n = 0, i, j, k
    cdef double s, d, inv_d
    cdef double* L = aug
    cdef double* y

    for i in range(K):
        if F[i] == 1:
            map_idx[n] = i
            n += 1

    if n == 0:
        return 0

    y = &aug[n * n]

    # Cholesky factorization: A_sub = L L^T (lower triangular)
    for j in range(n):
        s = 0.0
        for k in range(j):
            s += L[j * n + k] * L[j * n + k]
        d = A[map_idx[j] * K + map_idx[j]] - s
        if d <= 1e-14:
            return -1
        L[j * n + j] = sqrt(d)
        inv_d = 1.0 / L[j * n + j]
        for i in range(j + 1, n):
            s = 0.0
            for k in range(j):
                s += L[i * n + k] * L[j * n + k]
            L[i * n + j] = (A[map_idx[i] * K + map_idx[j]] - s) * inv_d

    # Forward substitution: L y = b_sub
    for i in range(n):
        s = 0.0
        for k in range(i):
            s += L[i * n + k] * y[k]
        y[i] = (b[map_idx[i]] - s) / L[i * n + i]

    # Backward substitution: L^T x_sub = y
    for i in range(n - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, n):
            s += L[k * n + i] * x[map_idx[k]]
        x[map_idx[i]] = (y[i] - s) / L[i * n + i]

    return n

# Exact NNLS using Block Principal Pivoting
cdef void _exact_nnls_bpp_ptr(const double* A, const double* A_inv, const double* b, double* x, int K, double* aug, int* map_idx, int* F, double* y) noexcept nogil:
    """
    Description:
    Computes Exact Non-Negative Least Squares (NNLS) solution using Block Principal Pivoting.

    Args:
        A (const double*): Positive-definite matrix A (K x K).
        A_inv (const double*): Precomputed inverse of matrix A (K x K).
        b (const double*): Target vector b (K).
        x (double*): Current and output solution vector x (K).
        K (int): Number of variables.
        aug (double*): Temporary buffer for augmented matrix.
        map_idx (int*): Temporary buffer for index mapping.
        F (int*): Temporary buffer for active set (Free/Fixed).
        y (double*): Temporary buffer for gradient/dual variable vector.

    Returns:
        None
    """
    cdef int i, j, idx, iter_count, n_free
    cdef bint all_nonneg = True, changed
    cdef double acc
    
    # Iteration 0: Analytical unconstrained solution x = A_inv @ b
    for i in range(K):
        acc = 0.0
        for j in range(K):
            acc += A_inv[i * K + j] * b[j]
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

    # Iterations 1..49: Reduced sub-systems for variables violating bounds
    for iter_count in range(1, 50):
        for i in range(K):
            if F[i] == 0:
                x[i] = 0.0
                
        n_free = solve_subset_ptr(A, b, x, F, K, aug, map_idx)
        if n_free < 0:
            break

        for i in range(K):
            if F[i] == 0:
                acc = -b[i]
                for idx in range(n_free):
                    j = map_idx[idx]
                    acc += A[i * K + j] * x[j]
                y[i] = acc
            else:
                y[i] = 0.0

        changed = False
        for i in range(K):
            if F[i] == 1 and x[i] < -1e-8:
                F[i] = 0
                changed = True
            elif F[i] == 0 and y[i] < -1e-8:
                F[i] = 1
                changed = True

        if not changed:
            break

# Exact BVLS using Block Principal Pivoting
cdef void _exact_bvls_bpp_ptr(const double* A, const double* A_inv, const double* b, double* x, int K, double* aug, int* map_idx, int* F, int* U, double* y, double* b_subset, double lower, double upper) noexcept nogil:
    """
    Description:
    Computes Exact Bounded Variable Least Squares (BVLS) solution using Block Principal Pivoting.

    Args:
        A (const double*): Positive-definite matrix A (K x K).
        A_inv (const double*): Precomputed inverse of matrix A (K x K).
        b (const double*): Target vector b (K).
        x (double*): Current and output solution vector x (K).
        K (int): Number of variables.
        aug (double*): Temporary buffer for augmented matrix.
        map_idx (int*): Temporary buffer for index mapping.
        F (int*): Temporary buffer for active set indicator (Free/Fixed).
        U (int*): Temporary buffer for indicator if fixed at Upper bound (1) or Lower bound (0).
        y (double*): Temporary buffer for gradient vector.
        b_subset (double*): Temporary buffer for adjusted target vector.
        lower (double): Lower bound for variables.
        upper (double): Upper bound for variables.

    Returns:
        None
    """
    cdef int i, j, iter_count
    cdef bint changed = False
    cdef double acc
    
    # Iteration 0: Analytical unconstrained solution x = A_inv @ b
    for i in range(K):
        acc = 0.0
        for j in range(K):
            acc += A_inv[i * K + j] * b[j]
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
        
    for iter_count in range(1, 50):
        for i in range(K):
            if F[i] == 1:
                b_subset[i] = b[i]
                for j in range(K):
                    if F[j] == 0:
                        if U[j] == 1:
                            b_subset[i] -= A[i * K + j] * upper
                        else:
                            b_subset[i] -= A[i * K + j] * lower
        
        if solve_subset_ptr(A, b_subset, x, F, K, aug, map_idx) < 0:
            break
            
        for i in range(K):
            if F[i] == 0:
                if U[i] == 1:
                    x[i] = upper
                else:
                    x[i] = lower
                    
        for i in range(K):
            y[i] = -b[i]
            for j in range(K):
                y[i] += A[i * K + j] * x[j]

        changed = False
        for i in range(K):
            if F[i] == 1:
                if x[i] < lower - 1e-8:
                    F[i] = 0
                    U[i] = 0
                    changed = True
                elif x[i] > upper + 1e-8:
                    F[i] = 0
                    U[i] = 1
                    changed = True
            else: # Fixed
                if U[i] == 0: # At Lower bound
                    if y[i] < -1e-8:
                        F[i] = 1
                        U[i] = 0
                        changed = True
                else: # At Upper bound
                    if y[i] > 1e-8:
                        F[i] = 1
                        U[i] = 0
                        changed = True

        if not changed:
            break

# Batch NNLS solver
cpdef void batch_nnls_bpp(double[:, ::1] A_cov, double[:, ::1] B_target, double[:, ::1] Out_mat):
    """
    Description:
    Solves NNLS for a batch of target vectors against a single covariance matrix.
    Parallelized across targets.

    Args:
        A_cov (double[:, ::1]): Single covariance matrix (K x K).
        B_target (double[:, ::1]): Batch of target vectors (M x K).
        Out_mat (double[:, ::1]): Matrix to store solutions (M x K).

    Returns:
        None
    """
    cdef int M = B_target.shape[0]
    cdef int K = A_cov.shape[0]
    cdef int i
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    cdef bint ok
    cdef const double* A_ptr = &A_cov[0, 0]
    cdef double[:, ::1] A_inv = np.ascontiguousarray(np.linalg.pinv(A_cov), dtype=np.float64)
    cdef const double* A_inv_ptr = &A_inv[0, 0]
    
    cdef void* ws
    cdef double* aug
    cdef double* y
    cdef int* map_idx
    cdef int* F
    cdef size_t n_dbl = <size_t>K * (K + 2)
    cdef size_t ws_bytes = n_dbl * sizeof(double) + <size_t>2 * K * sizeof(int)

    if M <= 0 or K <= 0:
        return

    with nogil, parallel():
        ws = malloc(ws_bytes)
        ok = (ws != NULL)
        if not ok:
            err_ptr[0] = 1
            aug = NULL
            y = NULL
            map_idx = NULL
            F = NULL
        else:
            aug = <double*>ws
            y = aug + <size_t>K * (K + 1)
            map_idx = <int*>(aug + n_dbl)
            F = map_idx + K

        for i in prange(M, schedule='static'):
            if ok:
                _exact_nnls_bpp_ptr(A_ptr, A_inv_ptr, &B_target[i, 0], &Out_mat[i, 0], K, aug, map_idx, F, y)

        free(ws)
    if alloc_err:
        raise MemoryError("Out of memory allocating NNLS thread workspace")

# Batch BVLS solver
cpdef void batch_bvls_bpp(double[:, ::1] A_cov, double[:, ::1] B_target, double[:, ::1] Out_mat, double lower, double upper):
    """
    Description:
    Solves BVLS for a batch of target vectors against a single covariance matrix.
    Parallelized across targets.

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
    cdef int i
    cdef int alloc_err = 0
    cdef int* err_ptr = &alloc_err
    cdef bint ok
    cdef const double* A_ptr = &A_cov[0, 0]
    cdef double[:, ::1] A_inv = np.ascontiguousarray(np.linalg.pinv(A_cov), dtype=np.float64)
    cdef const double* A_inv_ptr = &A_inv[0, 0]
    
    cdef void* ws
    cdef double* aug
    cdef double* y
    cdef double* b_subset
    cdef int* map_idx
    cdef int* F
    cdef int* U
    cdef size_t n_dbl = <size_t>K * (K + 3)
    cdef size_t ws_bytes = n_dbl * sizeof(double) + <size_t>3 * K * sizeof(int)

    if M <= 0 or K <= 0:
        return

    with nogil, parallel():
        ws = malloc(ws_bytes)
        ok = (ws != NULL)
        if not ok:
            err_ptr[0] = 1
            aug = NULL
            y = NULL
            b_subset = NULL
            map_idx = NULL
            F = NULL
            U = NULL
        else:
            aug = <double*>ws
            y = aug + <size_t>K * (K + 1)
            b_subset = y + K
            map_idx = <int*>(aug + n_dbl)
            F = map_idx + K
            U = F + K

        for i in prange(M, schedule='static'):
            if ok:
                _exact_bvls_bpp_ptr(A_ptr, A_inv_ptr, &B_target[i, 0], &Out_mat[i, 0], K, aug, map_idx, F, U, y, b_subset, lower, upper)

        free(ws)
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
    """
    cdef:
        int M = P.shape[0]
        int K = P.shape[1]
        int L = Z.shape[1]
        int n_threads = omp.omp_get_max_threads()
        int j, k, l, t, tid
        int alloc_err = 0
        int* err_ptr = &alloc_err
        size_t acc_stride = <size_t>K * K + <size_t>L * K
        size_t n_dbl = <size_t>K * (K + 4)
        size_t ws_bytes = n_dbl * sizeof(double) + <size_t>3 * K * sizeof(int)
        double[:, ::1] A_inv = np.ascontiguousarray(np.linalg.pinv(A_cov), dtype=np.float64)
        double* acc_all
        double* acc
        void* ws
        double* aug
        double* y
        double* b_subset
        double* b
        int* map_idx
        int* F
        int* U
        double* p
        const double* z
        double v, wv
    if M <= 0 or K <= 0:
        return
    if n_threads < 1:
        n_threads = 1
    acc_all = <double*>calloc(<size_t>n_threads * acc_stride, sizeof(double))
    if acc_all == NULL:
        raise MemoryError("als_p_step")
    with nogil, parallel(num_threads=n_threads):
        tid = omp.omp_get_thread_num()
        acc = acc_all + <size_t>tid * acc_stride
        ws = malloc(ws_bytes)
        if ws == NULL:
            err_ptr[0] = 1
        aug = <double*>ws
        y = aug + <size_t>K * (K + 1)
        b_subset = y + K
        b = b_subset + K
        map_idx = <int*>(aug + n_dbl)
        F = map_idx + K
        U = F + K
        for j in prange(M, schedule='static'):
            if ws != NULL:
                z = &Z[j, 0]
                p = &P[j, 0]
                for k in range(K):
                    v = 0.0
                    for l in range(L):
                        v = v + z[l] * C[l, k]
                    b[k] = v
                _exact_bvls_bpp_ptr(&A_cov[0, 0], &A_inv[0, 0], b, p, K, aug, map_idx, F, U,
                                    y, b_subset, lower, upper)
                for k in range(K):
                    v = p[k]
                    if v < 1e-5:
                        v = 1e-5
                    elif v > 1.0 - 1e-5:
                        v = 1.0 - 1e-5
                    p[k] = v
                for k in range(K):
                    wv = p[k] * w2[j]
                    for l in range(K):
                        acc[l * K + k] += p[l] * wv
                    for l in range(L):
                        acc[<size_t>K * K + l * K + k] += z[l] * wv
        free(ws)
    if alloc_err:
        free(acc_all)
        raise MemoryError("Out of memory allocating ALS thread workspace")
    for l in range(K):
        for k in range(K):
            v = 0.0
            for t in range(n_threads):
                v += acc_all[<size_t>t * acc_stride + l * K + k]
            PtWP[l, k] = v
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
    Returns rmse(Qn, Q).
    """
    cdef:
        int N = Q.shape[0]
        int K = Q.shape[1]
        int L = Va.shape[1]
        int n_threads = omp.omp_get_max_threads()
        int i, k, l, t, tid
        int alloc_err = 0
        int* err_ptr = &alloc_err
        size_t acc_stride = <size_t>K * K + <size_t>L * K + 1
        size_t n_dbl = <size_t>K * (K + 4)
        size_t ws_bytes = n_dbl * sizeof(double) + <size_t>3 * K * sizeof(int)
        double[:, ::1] A_inv = np.ascontiguousarray(np.linalg.pinv(A_cov), dtype=np.float64)
        double* acc_all
        double* acc
        void* ws
        double* aug
        double* y
        double* b_subset
        double* b
        int* map_idx
        int* F
        int* U
        double* qn
        double* qx
        const double* q
        const double* va
        double v, d, sq = 0.0
        bint extrap = beta > 0.0
    if N <= 0 or K <= 0:
        return 0.0
    if n_threads < 1:
        n_threads = 1
    acc_all = <double*>calloc(<size_t>n_threads * acc_stride, sizeof(double))
    if acc_all == NULL:
        raise MemoryError("als_q_step")
    with nogil, parallel(num_threads=n_threads):
        tid = omp.omp_get_thread_num()
        acc = acc_all + <size_t>tid * acc_stride
        ws = malloc(ws_bytes)
        if ws == NULL:
            err_ptr[0] = 1
        aug = <double*>ws
        y = aug + <size_t>K * (K + 1)
        b_subset = y + K
        b = b_subset + K
        map_idx = <int*>(aug + n_dbl)
        F = map_idx + K
        U = F + K
        for i in prange(N, schedule='static'):
            if ws != NULL:
                va = &Va[i, 0]
                q = &Q[i, 0]
                qn = &Qn[i, 0]
                qx = &Qx[i, 0]
                for k in range(K):
                    v = 0.0
                    for l in range(L):
                        v = v + va[l] * D[l, k]
                    b[k] = v
                _exact_bvls_bpp_ptr(&A_cov[0, 0], &A_inv[0, 0], b, qn, K, aug, map_idx, F, U,
                                    y, b_subset, lower, upper)
                _als_norm_row(qn, K)
                for k in range(K):
                    d = qn[k] - q[k]
                    acc[acc_stride - 1] += d * d
                    if extrap:
                        qx[k] = qn[k] + beta * d
                    else:
                        qx[k] = qn[k]
                if extrap:
                    _als_norm_row(qx, K)
                for k in range(K):
                    for l in range(K):
                        acc[l * K + k] += qx[l] * qx[k]
                    for l in range(L):
                        acc[<size_t>K * K + l * K + k] += va[l] * qx[k]
        free(ws)
    if alloc_err:
        free(acc_all)
        raise MemoryError("Out of memory allocating ALS thread workspace")
    for l in range(K):
        for k in range(K):
            v = 0.0
            for t in range(n_threads):
                v += acc_all[<size_t>t * acc_stride + l * K + k]
            QtQ[l, k] = v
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
