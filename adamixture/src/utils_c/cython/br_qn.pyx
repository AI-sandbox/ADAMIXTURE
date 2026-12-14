# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cython.parallel import parallel, prange
cimport openmp
from libc.math cimport fabs, isfinite, log
from libc.stdint cimport int32_t, int64_t, uint8_t
from libc.stdlib cimport calloc, free, malloc

# ZAL Quasi-Newton: update float32 U and V history matrices
cpdef void update_UV_ZAL(float[::1] U_flat, float[::1] V_flat, const double[::1] x, const double[::1] x_next,
                         const double[::1] x_next2, const int iteration, const int Q_hist, const Py_ssize_t dim) noexcept nogil:
    """
    Updates float32 U and V history matrices in parallel.
    """
    cdef:
        Py_ssize_t col = (iteration - 1) % Q_hist
        Py_ssize_t offset = col * dim
        Py_ssize_t i

    for i in prange(dim, schedule='static'):
        U_flat[offset + i] = <float>(x_next[i] - x[i])
        V_flat[offset + i] = <float>(x_next2[i] - x_next[i])


cpdef void qn_apply_ZAL(double[::1] x_qn, const double[::1] x_next, const double[::1] x_next2,
                        const float[::1] V_flat, const int n_cols, const Py_ssize_t dim,
                        const double[::1] coeff_workspace, const double scale) noexcept nogil:
    """
    Applies a pre-projection damped ZAL step toward x_next2 in parallel:
        x_qn = (1 - scale) * x_next2 + scale * (x_next - V @ coeff).
    """
    cdef:
        int q = n_cols
        Py_ssize_t k
        int i
        double val_qn
        double om_scale = 1.0 - scale

    for k in prange(dim, schedule='static'):
        val_qn = x_next[k]
        for i in range(q):
            val_qn = val_qn - (<double>V_flat[i * dim + k]) * coeff_workspace[i]
        x_qn[k] = om_scale * x_next2[k] + scale * val_qn


# ZAL Quasi-Newton: solve linear system and compute full-step extrapolated point
cpdef bint qn_extrapolate_ZAL(double[::1] x_qn, const double[::1] x_next, const double[::1] x,
                              const float[::1] U_flat, const float[::1] V_flat, const int n_cols,
                              const Py_ssize_t dim, double[::1] UtUmV_workspace, double[::1] coeff_workspace):
    """
    Solves U^T (U - V) c = U^T (x - x_next) with deterministic per-thread reduction,
    relative Tikhonov ridge, and singularity/coefficient guards, then writes
    x_qn = x_next - V @ c. Returns True on a well-conditioned step, False otherwise.
    """
    cdef:
        int q = n_cols
        int stride = q + 1
        int mat_size = q * stride
        # Per-thread slot: the thread's partial [U^T(U - V) | U^T(x - x_next)] block plus
        # its private q-length U - V scratch row (a function-scope C array would be shared
        # by every thread of the parallel block).
        int slot = mat_size + q
        int n_threads = openmp.omp_get_max_threads()
        int tid, t, team
        Py_ssize_t k, start, end, chunk
        int i, j, inner_i, inner_j, idx, max_row
        double max_val, temp, pivot, trace, ridge, max_coeff
        double* thread_mats
        double* local_mat
        double* diff_UV
        double diff_x, u_ik

    if n_threads < 1:
        n_threads = 1
    if q <= 0:
        return False

    thread_mats = <double*>calloc(<size_t>n_threads * <size_t>slot, sizeof(double))
    if thread_mats == NULL:
        raise MemoryError("Out of memory allocating ZAL extrapolation thread workspace")

    # 1. Build U^T (U - V) and U^T (x - x_next) per thread over contiguous ranges of
    #    the actual team (which can be smaller than omp_get_max_threads()), then sum the
    #    per-thread blocks in thread order.
    with nogil, parallel():
        tid = openmp.omp_get_thread_num()
        team = openmp.omp_get_num_threads()
        chunk = (dim + team - 1) // team
        start = <Py_ssize_t>tid * chunk
        end = start + chunk
        if end > dim:
            end = dim
        local_mat = thread_mats + <size_t>tid * <size_t>slot
        diff_UV = local_mat + mat_size
        for k in range(start, end):
            diff_x = x[k] - x_next[k]
            for inner_j in range(q):
                diff_UV[inner_j] = <double>U_flat[inner_j * dim + k] - <double>V_flat[inner_j * dim + k]
            for inner_i in range(q):
                u_ik = <double>U_flat[inner_i * dim + k]
                for inner_j in range(q):
                    local_mat[inner_i * stride + inner_j] += u_ik * diff_UV[inner_j]
                local_mat[inner_i * stride + q] += u_ik * diff_x

    for idx in range(mat_size):
        temp = 0.0
        for t in range(n_threads):
            temp += thread_mats[<size_t>t * <size_t>slot + idx]
        UtUmV_workspace[idx] = temp
    free(thread_mats)

    # Relative diagonal ridge to stabilize near-collinear secant pairs
    trace = 0.0
    for i in range(q):
        trace += fabs(UtUmV_workspace[i * stride + i])
    ridge = 1e-12 * (trace / q)
    if ridge < 1e-300:
        ridge = 1e-300
    for i in range(q):
        UtUmV_workspace[i * stride + i] += ridge

    # 2. Solve UtUmV_workspace @ coeff_workspace = rhs via Gaussian elimination
    for i in range(q):
        max_row = i
        max_val = fabs(UtUmV_workspace[i * stride + i])
        for j in range(i + 1, q):
            temp = fabs(UtUmV_workspace[j * stride + i])
            if temp > max_val:
                max_val = temp
                max_row = j

        if max_val <= 1e-15 or not isfinite(max_val):
            return False

        if max_row != i:
            for j in range(stride):
                temp = UtUmV_workspace[i * stride + j]
                UtUmV_workspace[i * stride + j] = UtUmV_workspace[max_row * stride + j]
                UtUmV_workspace[max_row * stride + j] = temp

        pivot = UtUmV_workspace[i * stride + i]
        for j in range(i, stride):
            UtUmV_workspace[i * stride + j] /= pivot

        for j in range(q):
            if j != i:
                temp = UtUmV_workspace[j * stride + i]
                for inner_j in range(i, stride):
                    UtUmV_workspace[j * stride + inner_j] -= temp * UtUmV_workspace[i * stride + inner_j]

    # Extract and validate coefficients
    max_coeff = 0.0
    for i in range(q):
        temp = UtUmV_workspace[i * stride + q]
        if not isfinite(temp):
            return False
        coeff_workspace[i] = temp
        if fabs(temp) > max_coeff:
            max_coeff = fabs(temp)
    if max_coeff > 100.0:
        return False

    # 3. Compute x_qn = x_next - V @ coeff
    qn_apply_ZAL(x_qn, x_next, x_next, V_flat, q, dim, coeff_workspace, 1.0)
    return True

# Computing the sum of squared binomial deviance residuals
cpdef double deviance_squared_sum(uint8_t[::1] geno_values, int64_t[:] flat_entries, double[:,::1] P, 
                                  double[:,::1] Q, Py_ssize_t N) noexcept nogil:
    """
    Computes the sum of squared binomial deviance residuals using pre-extracted genotype values.
    """
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, k
        int64_t idx
        Py_ssize_t row, col
        uint8_t g_u8
        double mu, dev
        double total = 0.0
        double eps = 1e-10

    for i in prange(n_entries, schedule='static'):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        g_u8 = geno_values[i]

        mu = 0.0
        for k in range(K):
            mu = mu + Q[col, k] * P[row, k]
        mu = 2.0 * mu

        if mu < eps:
            mu = eps
        elif mu > 2.0 - eps:
            mu = 2.0 - eps

        if g_u8 == 0:
            dev = 2.0 * log(2.0 / (2.0 - mu))
        elif g_u8 == 1:
            dev = -log(mu * (2.0 - mu))
        else:
            dev = 2.0 * log(2.0 / mu)

        total += dev

    return total

cpdef void mask_entries_i32(uint8_t[:, ::1] G, int32_t[:] flat_entries, uint8_t[::1] saved_values, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t i, row, col, byte_index
        uint8_t shift
        int32_t idx
        uint8_t* g_flat = &G[0, 0]

    # SNPs in the same byte must be updated serially to preserve other lanes.
    for i in range(n_entries):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        byte_index = (row >> 2) * N + col
        shift = <uint8_t>((row & 3) << 1)
        saved_values[i] = (g_flat[byte_index] >> shift) & 3
        g_flat[byte_index] |= <uint8_t>(3 << shift)

cpdef void restore_entries_i32(uint8_t[:, ::1] G, int32_t[:] flat_entries, uint8_t[::1] saved_values, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t i, row, col, byte_index
        uint8_t shift
        int32_t idx
        uint8_t* g_flat = &G[0, 0]

    # SNPs in the same byte must be updated serially to preserve other lanes.
    for i in range(n_entries):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        byte_index = (row >> 2) * N + col
        shift = <uint8_t>((row & 3) << 1)
        g_flat[byte_index] = (g_flat[byte_index] & <uint8_t>~(3 << shift)) | (saved_values[i] << shift)

cpdef void mask_entries_i64(uint8_t[:, ::1] G, int64_t[:] flat_entries, uint8_t[::1] saved_values, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t i, row, col, byte_index
        uint8_t shift
        int64_t idx
        uint8_t* g_flat = &G[0, 0]

    # SNPs in the same byte must be updated serially to preserve other lanes.
    for i in range(n_entries):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        byte_index = (row >> 2) * N + col
        shift = <uint8_t>((row & 3) << 1)
        saved_values[i] = (g_flat[byte_index] >> shift) & 3
        g_flat[byte_index] |= <uint8_t>(3 << shift)

cpdef void restore_entries_i64(uint8_t[:, ::1] G, int64_t[:] flat_entries, uint8_t[::1] saved_values, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t i, row, col, byte_index
        uint8_t shift
        int64_t idx
        uint8_t* g_flat = &G[0, 0]

    # SNPs in the same byte must be updated serially to preserve other lanes.
    for i in range(n_entries):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        byte_index = (row >> 2) * N + col
        shift = <uint8_t>((row & 3) << 1)
        g_flat[byte_index] = (g_flat[byte_index] & <uint8_t>~(3 << shift)) | (saved_values[i] << shift)

cpdef double deviance_squared_sum_i32(uint8_t[::1] geno_values, int32_t[:] flat_entries, double[:,::1] P,
                                      double[:,::1] Q, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t n_entries = flat_entries.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, k
        int32_t idx
        Py_ssize_t row, col
        uint8_t g_u8
        double mu, dev
        double total = 0.0
        double eps = 1e-10

    for i in prange(n_entries, schedule='static'):
        idx = flat_entries[i]
        row = idx // N
        col = idx % N
        g_u8 = geno_values[i]

        mu = 0.0
        for k in range(K):
            mu = mu + Q[col, k] * P[row, k]
        mu = 2.0 * mu

        if mu < eps:
            mu = eps
        elif mu > 2.0 - eps:
            mu = 2.0 - eps

        if g_u8 == 0:
            dev = 2.0 * log(2.0 / (2.0 - mu))
        elif g_u8 == 1:
            dev = -log(mu * (2.0 - mu))
        else:
            dev = 2.0 * log(2.0 / mu)

        total += dev

    return total
