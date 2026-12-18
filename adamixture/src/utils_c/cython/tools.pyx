# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cpython.buffer cimport PyBUF_READ
from cpython.memoryview cimport PyMemoryView_FromMemory
cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fmax, fmin, log, sqrtf, sqrt
from libc.stdlib cimport calloc, free, malloc
from libc.stdint cimport uint8_t, uint32_t, uintptr_t, int32_t, uint64_t

import os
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
    void adm_ll_fill_p4(const uint8_t* g_row,
                        const double* r0, const double* r1,
                        const double* r2, const double* r3,
                        double* p4, size_t n)
    void adm_ll_fill_p1(const uint8_t* g_row, uint8_t shift,
                        const double* r_in, double* p1, size_t n)


cdef extern from "fast_cpu.h" nogil:
    size_t adm_fast_np(size_t N)
    size_t adm_fl_ws_bytes()
    void adm_fl_prepare(const double* Q, size_t N, size_t Np, int K,
                        size_t i0, size_t i1, double* Qt)
    size_t adm_fs_ws_bytes(int kp)
    void adm_fs_prepare(const float* O, size_t N, size_t Np, int kp,
                        size_t i0, size_t i1, float* Ot)
    void adm_fs_xo_tile(const uint8_t* G, size_t N, size_t Np, int kp,
                        const float* f, const float* w, size_t j0, int c,
                        const float* Ot, float* out, void* ws)
    void adm_fs_xtp_block(const uint8_t* G, size_t N, size_t M, int kp,
                          const float* f, const float* w, const float* Pin,
                          size_t i0, int nb, float* out, void* ws)
    void adm_fs_xtx_tile(const uint8_t* G, size_t N, size_t Np, int kp,
                         const float* f, const float* w, size_t j0, int c,
                         const float* Ot, double* H, void* ws)
    double adm_fl_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P,
                       size_t j0, int c, const double* Qt, void* ws)
    void adm_log_array(const double* x, double* y, size_t n)
    enum:
        ADM_FL_TILE
        ADM_FS_TILE
        ADM_FS_NI
        ADM_FL_KMAX


cdef extern from "fast_io.h" nogil:
    ctypedef struct adm_io_buf_t:
        char* data
        size_t len
        size_t cap
    void adm_io_buf_free(adm_io_buf_t* b)
    int adm_io_format_rows_fast9(const double* chunk_mat, size_t r0, size_t r1, size_t K, char* chunk_out)
    int adm_io_format_rows_var(const double* chunk_mat, size_t r0, size_t r1, size_t K, adm_io_buf_t* out)


def log_array(double[::1] x):
    """Vectorised log used by the fused log-likelihood (accuracy tests)."""
    out = np.empty(x.shape[0], dtype=np.float64)
    cdef double[::1] y = out
    if x.shape[0] >= 4:
        adm_log_array(&x[0], &y[0], <size_t>(x.shape[0] - x.shape[0] % 4))
    return out[: x.shape[0] - x.shape[0] % 4]


cdef double _ll_packed_fast(const uint8_t* G, size_t M, size_t N, const double* P,
                            const double* Q, int K, int* err) noexcept nogil:
    cdef:
        size_t Np = adm_fast_np(N)
        int n_prep = <int>((Np + 1023) // 1024)
        int n_tiles = <int>((M + ADM_FL_TILE - 1) // ADM_FL_TILE)
        int blk, tile, c
        size_t i0, i1, j0
        size_t ws_bytes = adm_fl_ws_bytes()
        bint ok
        double ll = 0.0
        double* Qt
        void* ws

    Qt = <double*>malloc(<size_t>K * Np * sizeof(double))
    if Qt == NULL:
        err[0] = 1
        return 0.0
    for blk in prange(n_prep, schedule='static'):
        i0 = <size_t>blk * 1024
        i1 = i0 + 1024
        if i1 > Np:
            i1 = Np
        adm_fl_prepare(Q, N, Np, K, i0, i1, Qt)
    with parallel():
        ws = malloc(ws_bytes)
        ok = (ws != NULL)
        if not ok:
            err[0] = 1
        for tile in prange(n_tiles, schedule='dynamic', chunksize=4):
            if ok:
                j0 = <size_t>tile * ADM_FL_TILE
                c = <int>(M - j0)
                if c > ADM_FL_TILE:
                    c = ADM_FL_TILE
                ll += adm_fl_tile(G, N, Np, K, P, j0, c, Qt, ws)
        free(ws)
    free(Qt)
    return ll

cdef enum:
    LL_CHUNK = 256

# Log-likelihood of up to LL_CHUNK consecutive individuals of one SNP, with Q
# transposed (K x N) so the loops run over contiguous individuals and each genotype
# contributes a single branch-free log.
cdef double _chunk_loglike_t(const uint8_t* g_c, const double* p, const double* Qt,
                             Py_ssize_t i0, Py_ssize_t n, Py_ssize_t N, Py_ssize_t K,
                             double* r_buf) noexcept nogil:
    cdef:
        Py_ssize_t li, k
        uint8_t g_val
        double ll = 0.0, r, x, pk
        const double* qk

    for li in range(n):
        r_buf[li] = 0.0
    for k in range(K):
        pk = p[k]
        qk = Qt + k * N + i0
        for li in range(n):
            r_buf[li] += pk * qk[li]
    for li in range(n):
        r = r_buf[li]
        if r < 1e-15:
            r = 1e-15
        elif r > 1.0 - 1e-15:
            r = 1.0 - 1e-15
        g_val = g_c[li]
        if g_val == 0:
            x = (1.0 - r) * (1.0 - r)
        elif g_val == 1:
            x = r * (1.0 - r)
        elif g_val == 2:
            x = r * r
        else:
            x = 1.0
        r_buf[li] = x
    # Every factor is in [1e-30, 1], so a product of 8 cannot underflow.
    li = 0
    while li + 8 <= n:
        ll += log(r_buf[li] * r_buf[li + 1] * r_buf[li + 2] * r_buf[li + 3]
                  * r_buf[li + 4] * r_buf[li + 5] * r_buf[li + 6] * r_buf[li + 7])
        li = li + 8
    while li < n:
        ll += log(r_buf[li])
        li = li + 1
    return ll

cdef double _row_loglike_t(const uint8_t* g_row, const double* p, const double* Qt,
                           Py_ssize_t N, Py_ssize_t K, double* r_buf) noexcept nogil:
    cdef:
        Py_ssize_t i0 = 0, n
        double row_ll = 0.0
    while i0 < N:
        n = N - i0
        if n > LL_CHUNK:
            n = LL_CHUNK
        row_ll += _chunk_loglike_t(g_row + i0, p, Qt, i0, n, N, K, r_buf)
        i0 = i0 + n
    return row_ll

cdef double* _transpose_q(double[:,::1] Q) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t i, k
        double* Qt = <double*>malloc(<size_t>K * N * sizeof(double))
    if Qt == NULL:
        return NULL
    for k in range(K):
        for i in range(N):
            Qt[k * N + i] = Q[i, k]
    return Qt

# Calculate total log-likelihood
cpdef double loglikelihood(uint8_t[:,::1] G, double[:,::1] P, double[:,::1] Q):
    """
    Description:
    Calculates the total log-likelihood for the current model parameters (P, Q) given genotypes G.

    Args:
        G (uint8_t[:,::1]): Genotype matrix (SNPs x samples).
        P (double[:,::1]): Allele frequency matrix (SNPs x clusters).
        Q (double[:,::1]): Individual ancestry matrix (samples x clusters).

    Returns:
        double: The total log-likelihood.
    """
    cdef:
        Py_ssize_t M = G.shape[0]
        Py_ssize_t N = G.shape[1]
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t j
        int alloc_err = 0
        int* err_ptr = &alloc_err
        bint ok
        double ll = 0.0
        double* Qt
        double* ws

    if M == 0 or N == 0 or K == 0:
        return 0.0

    Qt = _transpose_q(Q)
    if Qt == NULL:
        raise MemoryError("Out of memory allocating Q transpose buffer")

    with nogil, parallel():
        ws = <double*>malloc(LL_CHUNK * sizeof(double))
        ok = (ws != NULL)
        if not ok:
            err_ptr[0] = 1
        for j in prange(M, schedule='guided'):
            if ok:
                ll += _row_loglike_t(&G[j, 0], &P[j, 0], Qt, N, K, ws)
        free(ws)
    free(Qt)
    if alloc_err:
        raise MemoryError("Out of memory allocating loglikelihood workspace")
    return ll


cdef enum:
    LL_SNP_TILE = 64
    LL_IND_TILE = 256


cdef double _ll_packed_tile(const uint8_t* G, const double* P, const double* Qt,
                            size_t j0, size_t c, size_t N, size_t K, double* r_tile) noexcept nogil:
    cdef:
        size_t i0, n, n4, r4, r, li
        uint8_t shift
        const uint8_t* g_row
        double* r0
        double* r1
        double* r2
        double* r3
        double p_buf[256]
        double tile_ll = 0.0

    i0 = 0
    while i0 < N:
        n = N - i0
        if n > LL_IND_TILE:
            n = LL_IND_TILE
        adm_dgemm_nn(<int>c, <int>n, <int>K, 1.0,
                     P + j0 * K, <int>K, Qt + i0, <int>N, 0.0, r_tile, <int>n)

        n4 = c >> 2
        for r4 in range(n4):
            g_row = G + ((j0 >> 2) + r4) * N + i0
            r0 = r_tile + (r4 << 2) * n
            r1 = r0 + n
            r2 = r1 + n
            r3 = r2 + n
            adm_ll_fill_p4(g_row, r0, r1, r2, r3, p_buf, n)
            li = 0
            while li + 8 <= n:
                tile_ll += (
                    log(p_buf[li] * p_buf[li + 1])
                    + log(p_buf[li + 2] * p_buf[li + 3])
                    + log(p_buf[li + 4] * p_buf[li + 5])
                    + log(p_buf[li + 6] * p_buf[li + 7])
                )
                li += 8
            while li + 2 <= n:
                tile_ll += log(p_buf[li] * p_buf[li + 1])
                li += 2
            if li < n:
                tile_ll += log(p_buf[li])

        for r in range(n4 << 2, c):
            g_row = G + ((j0 + r) >> 2) * N + i0
            shift = <uint8_t>(((j0 + r) & 3) << 1)
            r0 = r_tile + r * n
            adm_ll_fill_p1(g_row, shift, r0, p_buf, n)
            li = 0
            while li + 8 <= n:
                tile_ll += (
                    log(p_buf[li] * p_buf[li + 1])
                    + log(p_buf[li + 2] * p_buf[li + 3])
                    + log(p_buf[li + 4] * p_buf[li + 5])
                    + log(p_buf[li + 6] * p_buf[li + 7])
                )
                li += 8
            while li + 2 <= n:
                tile_ll += log(p_buf[li] * p_buf[li + 1])
                li += 2
            if li < n:
                tile_ll += log(p_buf[li])

        i0 += LL_IND_TILE
    return tile_ll


cpdef double loglikelihood_packed(uintptr_t G_ptr, size_t M, size_t N, double[:,::1] P, double[:,::1] Q):
    """
    Description:
    Calculates log-likelihood from a 2-bit packed genotype matrix without
    materialising the unpacked M x N matrix. Four SNP rows are stored per byte
    for each sample.
    """
    cdef:
        const uint8_t* G = <const uint8_t*>G_ptr
        Py_ssize_t K = Q.shape[1]
        Py_ssize_t n_tiles, tile, c_max, n_max
        size_t j0, c
        int prev_blas
        int alloc_err = 0
        int* err_ptr = &alloc_err
        bint ok
        double ll = 0.0
        double* Qt
        double* r_tile

    if M == 0 or N == 0 or K == 0:
        return 0.0
    if K <= ADM_FL_KMAX:
        with nogil:
            ll = _ll_packed_fast(G, M, N, &P[0, 0], &Q[0, 0], <int>K, err_ptr)
        if alloc_err:
            raise MemoryError("Out of memory allocating packed loglikelihood workspace")
        return ll

    Qt = _transpose_q(Q)
    if Qt == NULL:
        raise MemoryError("Out of memory allocating Q transpose buffer")

    n_tiles = <Py_ssize_t>((M + LL_SNP_TILE - 1) // LL_SNP_TILE)
    c_max = <Py_ssize_t>M if M < LL_SNP_TILE else LL_SNP_TILE
    n_max = <Py_ssize_t>N if N < LL_IND_TILE else LL_IND_TILE

    prev_blas = adm_blas_begin_single_thread()
    with nogil, parallel():
        r_tile = <double*>malloc(<size_t>c_max * n_max * sizeof(double))
        ok = (r_tile != NULL)
        if not ok:
            err_ptr[0] = 1
        for tile in prange(n_tiles, schedule='dynamic', chunksize=1):
            if ok:
                j0 = <size_t>tile * LL_SNP_TILE
                c = M - j0
                if c > LL_SNP_TILE:
                    c = LL_SNP_TILE
                ll += _ll_packed_tile(G, &P[0, 0], Qt, j0, c, N, <size_t>K, r_tile)
        free(r_tile)
    adm_blas_end_single_thread(prev_blas)
    free(Qt)
    if alloc_err:
        raise MemoryError("Out of memory allocating packed loglikelihood workspace")
    return ll

cdef inline float _snp_af(const uint8_t* r, size_t N) noexcept nogil:
    cdef:
        size_t y
        uint32_t sum_int = 0, valid_cnt = 0
        uint8_t g, is_valid
    for y in range(N):
        g = r[y]
        is_valid = (g != 3)
        sum_int += g if is_valid else 0
        valid_cnt += is_valid
    return <float>sum_int / <float>(2 * valid_cnt) if valid_cnt > 0 else 0.0

# Calculate SNP allele frequencies
cpdef void alleleFrequency(uint8_t[:, ::1] G, float[::1] f, int M, int N) noexcept nogil:
    """
    Description:
    Calculates the allele frequencies for each SNP in the genotype matrix G.

    Args:
        G (uint8_t[:, ::1]): Unpacked genotype matrix (SNPs x samples).
        f (float[::1]): Output vector for frequencies (SNPs).
        M (int): Number of SNPs.
        N (int): Number of individuals.

    Returns:
        None
    """
    cdef Py_ssize_t x
    for x in prange(M, schedule='guided'):
        f[x] = _snp_af(&G[x, 0], <size_t>N)


cdef inline void _af_packed_row(const uint8_t* g_row, float* f_out, Py_ssize_t valid, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t i
        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0
        uint8_t b, u0, u1, u2, u3, v0, v1, v2, v3
    for i in range(N):
        b = g_row[i]
        u0 = b & 0x03
        v0 = (u0 != 3)
        s0 += u0 if v0 else 0
        c0 += v0

        u1 = (b >> 2) & 0x03
        v1 = (u1 != 3)
        s1 += u1 if v1 else 0
        c1 += v1

        u2 = (b >> 4) & 0x03
        v2 = (u2 != 3)
        s2 += u2 if v2 else 0
        c2 += v2

        u3 = (b >> 6) & 0x03
        v3 = (u3 != 3)
        s3 += u3 if v3 else 0
        c3 += v3
    if valid >= 1:
        f_out[0] = <float>s0 / <float>(2 * c0) if c0 > 0 else 0.0
    if valid >= 2:
        f_out[1] = <float>s1 / <float>(2 * c1) if c1 > 0 else 0.0
    if valid >= 3:
        f_out[2] = <float>s2 / <float>(2 * c2) if c2 > 0 else 0.0
    if valid >= 4:
        f_out[3] = <float>s3 / <float>(2 * c3) if c3 > 0 else 0.0


cpdef void alleleFrequency_packed(const uint8_t[:, ::1] G, float[::1] f, Py_ssize_t M, Py_ssize_t N) noexcept nogil:
    """Calculate per-SNP allele frequencies directly from 2-bit packed genotypes."""
    cdef:
        Py_ssize_t M_bytes = (M + 3) // 4
        Py_ssize_t j4, base, valid
    for j4 in prange(M_bytes, schedule='static'):
        base = j4 << 2
        valid = M - base
        if valid > 4:
            valid = 4
        _af_packed_row(&G[j4, 0], &f[base], valid, N)


cdef inline Py_ssize_t _cnt_packed_row(const uint8_t* g_row, Py_ssize_t valid, Py_ssize_t N) noexcept nogil:
    cdef:
        Py_ssize_t i
        Py_ssize_t c0 = 0, c1 = 0, c2 = 0, c3 = 0, acc = 0
        uint8_t b
    for i in range(N):
        b = g_row[i]
        c0 += ((b & 0x03) != 3)
        c1 += (((b >> 2) & 0x03) != 3)
        c2 += (((b >> 4) & 0x03) != 3)
        c3 += (((b >> 6) & 0x03) != 3)
    if valid >= 1:
        acc += c0
    if valid >= 2:
        acc += c1
    if valid >= 3:
        acc += c2
    if valid >= 4:
        acc += c3
    return acc


cpdef Py_ssize_t count_non_missing_packed(const uint8_t[:, ::1] G, Py_ssize_t M, Py_ssize_t N) noexcept nogil:
    """Count non-missing genotype entries directly from 2-bit packed genotypes."""
    cdef:
        Py_ssize_t M_bytes = (M + 3) // 4
        Py_ssize_t j4, base, valid
        Py_ssize_t total = 0
    for j4 in prange(M_bytes, schedule='static'):
        base = j4 << 2
        valid = M - base
        if valid > 4:
            valid = 4
        total += _cnt_packed_row(&G[j4, 0], valid, N)
    return total


cdef enum:
    _MS_TILE = 64        # samples per tile (one cache line of a packed genotype row)
    _MS_ROWS = 2048      # packed rows per SNP block (8192 SNPs)
    _MS_SNPS = 8192      # = 4 * _MS_ROWS
    _MS_GEMM_MIN = 16    # missing SNPs of a sample in a block from which a GEMM pays off


# For a byte m = b & (b >> 1) & 0x55 of a packed genotype row: number of missing (code 3)
# slots and their positions 0..3.
cdef uint8_t _MS_NSLOT[256]
cdef uint8_t _MS_SLOT[256][4]


cdef void _ms_init_tables() noexcept:
    cdef int m, k, n
    for m in range(256):
        n = 0
        for k in range(4):
            if (m >> (2 * k)) & 1:
                _MS_SLOT[m][n] = <uint8_t>k
                n += 1
        _MS_NSLOT[m] = <uint8_t>n


_ms_init_tables()


cpdef void projection_missing_stats(const uint8_t[:, ::1] G, const double[:, ::1] P,
                                    Py_ssize_t M, Py_ssize_t n0, Py_ssize_t n1,
                                    double[:, :, ::1] A_miss, double[:, ::1] u_miss,
                                    double[::1] c_miss):
    """
    Description:
    For each sample n in [n0, n1), sums over the SNPs j where its genotype is missing
    (code 3): A_miss[n - n0] = sum_j p_j p_j^T, u_miss[n - n0] = sum_j p_j and
    c_miss[n - n0] = number of such SNPs. The outputs are overwritten.

    Samples are processed in tiles of 64 and SNPs in blocks of 2048. Within a block
    the missing SNPs of each sample are gathered and their outer products summed
    with one GEMM (P_sel^T P_sel); bytes without a missing genotype are skipped.

    Args:
        G (uint8_t[:, ::1]): 2-bit packed genotypes (ceil(M / 4) x N).
        P (double[:, ::1]): Allele frequencies (M x K).
        M (Py_ssize_t): Number of SNPs.
        n0 (Py_ssize_t): First sample of the block.
        n1 (Py_ssize_t): One past the last sample of the block.
        A_miss (double[:, :, ::1]): Output, (n1 - n0) x K x K.
        u_miss (double[:, ::1]): Output, (n1 - n0) x K.
        c_miss (double[::1]): Output, (n1 - n0).

    Returns:
        None
    """
    cdef:
        int K = <int>P.shape[1]
        Py_ssize_t nb = n1 - n0
        Py_ssize_t n_tiles = (nb + _MS_TILE - 1) // _MS_TILE
        Py_ssize_t M_bytes = (M + 3) // 4
        Py_ssize_t n_blk = (M_bytes + _MS_ROWS - 1) // _MS_ROWS
        Py_ssize_t tile, t0, r, rb0, rb1, j, blk
        const double* P_ptr
        const double* pj
        double* A
        double* u
        double* pbuf
        int32_t* idx
        int32_t* counts
        void* ws
        int t, nt, cnt, i, a, b, k, prev_blas
        uint8_t byte, m
        bint ok
        int alloc_err = 0
        int* err_ptr = &alloc_err
        size_t ws_bytes = (<size_t>_MS_TILE * _MS_SNPS + _MS_TILE) * sizeof(int32_t) \
                          + <size_t>_MS_SNPS * K * sizeof(double) + 64
    if nb <= 0 or K <= 0 or M <= 0:
        return
    P_ptr = &P[0, 0]

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel():
            ws = malloc(ws_bytes)
            ok = (ws != NULL)
            if not ok:
                err_ptr[0] = 1
                idx = NULL
                counts = NULL
                pbuf = NULL
            else:
                idx = <int32_t*>ws
                counts = idx + <size_t>_MS_TILE * _MS_SNPS
                pbuf = <double*>(counts + _MS_TILE)

            for tile in prange(n_tiles, schedule='dynamic'):
                if ok:
                    t0 = n0 + tile * _MS_TILE
                    nt = <int>(n1 - t0)
                    if nt > _MS_TILE:
                        nt = _MS_TILE
                    for t in range(nt):
                        c_miss[t0 - n0 + t] = 0.0
                        for a in range(K):
                            u_miss[t0 - n0 + t, a] = 0.0
                            for b in range(K):
                                A_miss[t0 - n0 + t, a, b] = 0.0
                    for blk in range(n_blk):
                        rb0 = blk * _MS_ROWS
                        rb1 = rb0 + _MS_ROWS
                        if rb1 > M_bytes:
                            rb1 = M_bytes
                        for t in range(nt):
                            counts[t] = 0
                        # gather the missing SNPs of each sample of the tile in this block
                        for r in range(rb0, rb1):
                            for t in range(nt):
                                byte = G[r, t0 + t]
                                m = byte & (byte >> 1) & 0x55  # low bit set for each code-3 slot
                                if m:
                                    cnt = counts[t]
                                    for k in range(_MS_NSLOT[m]):
                                        j = 4 * r + _MS_SLOT[m][k]
                                        if j < M:
                                            idx[t * _MS_SNPS + cnt] = <int32_t>j
                                            cnt += 1
                                    counts[t] = cnt
                        # sum p_j p_j^T over them
                        for t in range(nt):
                            cnt = counts[t]
                            if cnt == 0:
                                continue
                            A = &A_miss[t0 - n0 + t, 0, 0]
                            u = &u_miss[t0 - n0 + t, 0]
                            c_miss[t0 - n0 + t] += cnt
                            if cnt < _MS_GEMM_MIN:
                                for i in range(cnt):
                                    pj = P_ptr + <size_t>idx[t * _MS_SNPS + i] * K
                                    for a in range(K):
                                        u[a] += pj[a]
                                        for b in range(K):
                                            A[a * K + b] += pj[a] * pj[b]
                            else:
                                for i in range(cnt):
                                    pj = P_ptr + <size_t>idx[t * _MS_SNPS + i] * K
                                    for a in range(K):
                                        pbuf[i * K + a] = pj[a]
                                        u[a] += pj[a]
                                adm_dgemm_tn(K, K, cnt, 1.0, pbuf, K, pbuf, K, 1.0, A, K)

            free(ws)
    finally:
        adm_blas_end_single_thread(prev_blas)
    if alloc_err:
        raise MemoryError("Out of memory allocating missing-genotype workspace")


cdef enum:
    _PA_TILE = 64     # samples per tile
    _PA_SNPS = 256    # SNPs per block (a multiple of 4: whole packed rows)


cpdef void projection_accumulate(const uint8_t[:, ::1] G, const double[:, ::1] P, Py_ssize_t M,
                                 double[:, ::1] B, double[::1] s, double[::1] n_missing):
    """
    Description:
    One parallel pass over the packed genotypes for projection. For each sample n:
    B[n] = 0.5 * sum_j g_jn p_j, s[n] = sum_j g_jn and n_missing[n] = number of missing
    genotypes (code 3), which contribute nothing to B and s. The outputs are overwritten.

    Samples are processed in tiles of 64 (one tile per thread at a time) and SNPs in
    blocks of 256: the block is decoded into a small dense buffer and multiplied with
    the block of P by one GEMM, so no full-size temporary is created.

    Args:
        G (uint8_t[:, ::1]): 2-bit packed genotypes (ceil(M / 4) x N).
        P (double[:, ::1]): Allele frequencies (M x K).
        M (Py_ssize_t): Number of SNPs.
        B (double[:, ::1]): Output, N x K.
        s (double[::1]): Output, N.
        n_missing (double[::1]): Output, N.

    Returns:
        None
    """
    cdef:
        Py_ssize_t N = G.shape[1]
        int K = <int>P.shape[1]
        Py_ssize_t n_tiles = (N + _PA_TILE - 1) // _PA_TILE
        Py_ssize_t n_blk = (M + _PA_SNPS - 1) // _PA_SNPS
        Py_ssize_t tile, t0, blk, j0, j1, r, j
        double* gbuf
        double* srow
        double* mrow
        int t, nt, nj, k, a, prev_blas
        uint8_t byte, code
        double v
        int alloc_err = 0
        int* err_ptr = &alloc_err
    if G.shape[0] < (M + 3) // 4 or P.shape[0] < M or B.shape[0] != N or B.shape[1] != K \
            or s.shape[0] != N or n_missing.shape[0] != N:
        raise ValueError("projection_accumulate: inconsistent shapes")
    if N == 0 or K == 0:
        return

    prev_blas = adm_blas_begin_single_thread()
    try:
        with nogil, parallel():
            gbuf = <double*>malloc(<size_t>_PA_SNPS * _PA_TILE * sizeof(double))
            if gbuf == NULL:
                err_ptr[0] = 1
            for tile in prange(n_tiles, schedule='dynamic'):
                if gbuf != NULL:
                    t0 = tile * _PA_TILE
                    nt = <int>(N - t0)
                    if nt > _PA_TILE:
                        nt = _PA_TILE
                    srow = &s[t0]
                    mrow = &n_missing[t0]
                    for t in range(nt):
                        srow[t] = 0.0
                        mrow[t] = 0.0
                        for a in range(K):
                            B[t0 + t, a] = 0.0
                    for blk in range(n_blk):
                        j0 = blk * _PA_SNPS
                        j1 = j0 + _PA_SNPS
                        if j1 > M:
                            j1 = M
                        nj = <int>(j1 - j0)
                        # decode the block: gbuf[(j - j0) * nt + t] = dosage, 0 if missing
                        for r in range(j0 >> 2, (j1 + 3) >> 2):
                            for t in range(nt):
                                byte = G[r, t0 + t]
                                for k in range(4):
                                    j = 4 * r + k
                                    if j < j1:
                                        code = (byte >> (2 * k)) & 3
                                        if code == 3:
                                            v = 0.0
                                            mrow[t] += 1.0
                                        else:
                                            v = <double>code
                                            srow[t] += v
                                        gbuf[(j - j0) * nt + t] = v
                        # B[tile] += 0.5 * gbuf^T P[j0:j1]
                        adm_dgemm_tn(nt, K, nj, 0.5, gbuf, nt, &P[j0, 0], K, 1.0, &B[t0, 0], K)
            free(gbuf)
    finally:
        adm_blas_end_single_thread(prev_blas)
    if alloc_err:
        raise MemoryError("Out of memory allocating projection workspace")


# Calculate RMSE between matrices
cpdef double rmse_d(double[:,::1] Q1, double[:,::1] Q2, int N, int K) noexcept nogil:
    """
    Description:
    Calculates the Root Mean Square Error (RMSE) between two double matrices (Q1 and Q2).

    Args:
        Q1 (double[:,::1]): First matrix (samples x clusters).
        Q2 (double[:,::1]): Second matrix (samples x clusters).
        N (int): Number of samples.
        K (int): Number of clusters.

    Returns:
        double: The computed RMSE value.
    """
    cdef:
        size_t T = N * K
        size_t i
        double inv_T = 1.0 / <double>T
        double acc = 0.0
        double diff
        double* q1 = &Q1[0, 0]
        double* q2 = &Q2[0, 0]
    for i in range(T):
        diff = q1[i] - q2[i]
        acc += diff * diff
    return sqrt(acc * inv_T)

# Normalize vector to sum to 1
cdef inline void _norm_d(double* q, size_t K) noexcept nogil:
    """
    Description:
    Normalizes a row vector to sum to 1, with values clipped to ensure stability.

    Args:
        q (double*): The vector to normalize.
        K (size_t): Length of the vector (number of clusters).

    Returns:
        None
    """
    cdef:
        size_t k
        double t = 0.0, v = 0.0
        double raw, clipped
    for k in range(K):
        raw = q[k]
        if raw < 1e-5:
            clipped = 1e-5
        elif raw > 1.0-1e-5:
            clipped = 1.0-1e-5
        else:
            clipped = raw
        t += clipped
        q[k] = clipped
    v = 1.0 / t
    for k in range(K):
        q[k] *= v

# Normalize all rows of Q
cpdef void mapQ_d(double[:,::1] Q, int N, int K) noexcept nogil:
    """
    Description:
    Normalizes every row in the ancestry matrix Q so they each sum to 1.

    Args:
        Q (double[:,::1]): Ancestry matrix (samples x clusters).
        N (int): Number of samples.
        K (int): Number of populations.

    Returns:
        None
    """
    cdef Py_ssize_t j
    if N <= 0 or K <= 0:
        return
    if N < 64:
        for j in range(N):
            _norm_d(&Q[j, 0], K)
    else:
        for j in prange(N, schedule='static'):
            _norm_d(&Q[j, 0], K)

# Clip all entries of P to domain
cpdef void mapP_d(double[:,::1] P, int M, int K) noexcept nogil:
    """
    Description:
    Clips all elements of the allele frequency matrix P to the valid domain [1e-5, 1-1e-5].

    Args:
        P (double[:,::1]): Allele frequency matrix (SNPs x clusters).
        M (int): Number of SNPs.
        K (int): Number of populations.

    Returns:
        None
    """
    cdef:
        Py_ssize_t idx, total_mk
        double* p
    if M <= 0 or K <= 0:
        return
    total_mk = <Py_ssize_t>M * <Py_ssize_t>K
    p = &P[0, 0]
    if total_mk < 2048:
        for idx in range(total_mk):
            p[idx] = fmin(fmax(p[idx], 1e-5), 1.0 - 1e-5)
    else:
        for idx in prange(total_mk, schedule='static'):
            p[idx] = fmin(fmax(p[idx], 1e-5), 1.0 - 1e-5)


# Jensen-Shannon based divergence
cpdef double KL(double[:, ::1] Q1, double[:, ::1] Q2, int N, int K) noexcept nogil:
    """
    Description:
    Calculates the generalized Kullback-Leibler (KL) divergence between two ancestry matrices.
    Specifically, it calculates a symmetric divergence measure based on Jensen-Shannon.

    Args:
        Q1 (double[:, ::1]): First ancestry matrix (samples x clusters).
        Q2 (double[:, ::1]): Second ancestry matrix (samples x clusters).
        N (int): Number of samples.
        K (int): Number of clusters.

    Returns:
        double: The average divergence per sample.
    """
    cdef:
        Py_ssize_t i, k
        double eps = 1e-10
        double acc = 0.0
        double ai, bi, bi_pos, m
        double* pa
        double* pb
    for i in prange(N, schedule='guided'):
        pa = &Q1[i, 0]
        pb = &Q2[i, 0]
        for k in range(K):
            ai = pa[k]
            if ai > 0.0:
                bi = pb[k]
                bi_pos = bi if bi > 0.0 else 0.0
                m = 0.5 * (ai + bi_pos)
                acc += ai * log(ai / m + eps)
    return acc / <double>N

cpdef unpack_block(const uint8_t[:, ::1] G, Py_ssize_t start, Py_ssize_t end):
    """Decode a bounded SNP block from packed genotypes into uint8."""
    cdef:
        Py_ssize_t N = G.shape[1]
        Py_ssize_t nr = end - start
        Py_ssize_t row, col, locus
        uint8_t shift
        const uint8_t* source
        object output
        uint8_t[:, ::1] block
    if start < 0 or end < start or (end + 3) // 4 > G.shape[0]:
        raise ValueError("Invalid packed genotype block bounds")
    output = np.empty((nr, N), dtype=np.uint8)
    block = output
    for row in prange(nr, nogil=True, schedule='static'):
        locus = start + row
        source = &G[locus >> 2, 0]
        shift = <uint8_t>((locus & 3) << 1)
        for col in range(N):
            block[row, col] = (source[col] >> shift) & 3
    return output


# Fused SVD passes (genotypes decoded tile by tile, never materialised)
cpdef void svd_xo(const uint8_t[:, ::1] G, const int M, const int N,
                  const float[::1] f, const float[::1] w,
                  const float[:, ::1] O, float[:, ::1] out):
    """out = X O, X[j, i] = (g_ji - 2 f_j) * w_j (0 if missing; w None: 1); O is N x kp."""
    cdef:
        int kp = <int>O.shape[1]
        size_t Np = adm_fast_np(<size_t>N)
        int n_tiles = (M + ADM_FS_TILE - 1) // ADM_FS_TILE
        int n_prep = <int>((Np + 1023) // 1024)
        int tile, blk, c, err = 0
        int* errp = &err
        size_t i0, i1, j0
        const float* wp = &w[0] if w is not None else NULL
        float* Ot
        void* ws
    if O.shape[0] != N or out.shape[0] != M or out.shape[1] != kp:
        raise ValueError("svd_xo: shape mismatch")
    if M <= 0 or N <= 0:
        return
    Ot = <float*>malloc(<size_t>kp * Np * sizeof(float))
    if Ot == NULL:
        raise MemoryError("svd_xo")
    with nogil:
        for blk in prange(n_prep, schedule='static'):
            i0 = <size_t>blk * 1024
            i1 = i0 + 1024
            if i1 > Np:
                i1 = Np
            adm_fs_prepare(&O[0, 0], <size_t>N, Np, kp, i0, i1, Ot)
        with parallel():
            ws = malloc(adm_fs_ws_bytes(kp))
            if ws == NULL:
                errp[0] = 1
            for tile in prange(n_tiles, schedule='dynamic', chunksize=2):
                if ws != NULL:
                    j0 = <size_t>tile * ADM_FS_TILE
                    c = M - <int>j0
                    if c > ADM_FS_TILE:
                        c = ADM_FS_TILE
                    adm_fs_xo_tile(&G[0, 0], <size_t>N, Np, kp, &f[0], wp, j0, c,
                                   Ot, &out[0, 0], ws)
            free(ws)
    free(Ot)
    if err:
        raise MemoryError("svd_xo")


cpdef void svd_xtp(const uint8_t[:, ::1] G, const int M, const int N,
                   const float[::1] f, const float[::1] w,
                   const float[:, ::1] Pin, float[:, ::1] out):
    """out = X^T Pin (see svd_xo); Pin is M x kp, out is N x kp."""
    cdef:
        int kp = <int>Pin.shape[1]
        size_t Np = adm_fast_np(<size_t>N)
        int n_threads = omp.omp_get_max_threads()
        int nb, n_blk, blk, err = 0
        int* errp = &err
        size_t i0
        const float* wp = &w[0] if w is not None else NULL
        void* ws
    if Pin.shape[0] != M or out.shape[0] != N or out.shape[1] != kp:
        raise ValueError("svd_xtp: shape mismatch")
    if M <= 0 or N <= 0:
        return
    if n_threads < 1:
        n_threads = 1
    nb = <int>(Np // <size_t>(3 * n_threads)) // 16 * 16
    if nb < 16:
        nb = 16
    if nb > ADM_FS_NI:
        nb = ADM_FS_NI
    n_blk = <int>((Np + nb - 1) // nb)
    with nogil, parallel():
        ws = malloc(adm_fs_ws_bytes(kp))
        if ws == NULL:
            errp[0] = 1
        for blk in prange(n_blk, schedule='dynamic', chunksize=1):
            if ws != NULL:
                i0 = <size_t>blk * nb
                adm_fs_xtp_block(&G[0, 0], <size_t>N, <size_t>M, kp, &f[0], wp, &Pin[0, 0],
                                 i0, nb if i0 + nb <= Np else <int>(Np - i0), &out[0, 0], ws)
        free(ws)
    if err:
        raise MemoryError("svd_xtp")


cpdef bint svd_xtx_o(const uint8_t[:, ::1] G, const int M, const int N,
                     const float[::1] f, const float[::1] w,
                     const float[:, ::1] O, float[:, ::1] out):
    """
    Fused single-pass power iteration: out = X^T (X O), avoiding the M x kp
    intermediate buffer and keeping packed genotype tiles hot in cache.
    Returns True if executed, or False if per-thread workspace exceeds 256 MB
    (caller falls back to svd_xo + svd_xtp).
    """
    cdef:
        int kp = <int>O.shape[1]
        size_t Np = adm_fast_np(<size_t>N)
        int n_threads = omp.omp_get_max_threads()
        int n_tiles = (M + ADM_FS_TILE - 1) // ADM_FS_TILE
        int n_prep = <int>((Np + 1023) // 1024)
        size_t per_thread_elems = <size_t>kp * Np
        size_t total_bytes
        int tile, blk, c, tid, t, k, err = 0
        int* errp = &err
        size_t i0, i1, j0
        Py_ssize_t i
        const float* wp = &w[0] if w is not None else NULL
        float* Ot
        double* H_all
        double* H_t
        double acc
        void* ws
    if O.shape[0] != N or out.shape[0] != N or out.shape[1] != kp:
        raise ValueError("svd_xtx_o: shape mismatch")
    if M <= 0 or N <= 0:
        return True
    if n_threads < 1:
        n_threads = 1
    total_bytes = <size_t>n_threads * per_thread_elems * sizeof(double)
    if total_bytes > (<size_t>256 << 20):
        return False
    Ot = <float*>malloc(<size_t>kp * Np * sizeof(float))
    H_all = <double*>calloc(<size_t>n_threads * per_thread_elems, sizeof(double))
    if Ot == NULL or H_all == NULL:
        free(H_all)
        free(Ot)
        return False
    with nogil:
        for blk in prange(n_prep, schedule='static'):
            i0 = <size_t>blk * 1024
            i1 = i0 + 1024
            if i1 > Np:
                i1 = Np
            adm_fs_prepare(&O[0, 0], <size_t>N, Np, kp, i0, i1, Ot)
        with parallel():
            tid = omp.omp_get_thread_num()
            H_t = H_all + <size_t>tid * per_thread_elems
            ws = malloc(adm_fs_ws_bytes(kp))
            if ws == NULL:
                errp[0] = 1
            for tile in prange(n_tiles, schedule='dynamic', chunksize=2):
                if ws != NULL:
                    j0 = <size_t>tile * ADM_FS_TILE
                    c = M - <int>j0
                    if c > ADM_FS_TILE:
                        c = ADM_FS_TILE
                    adm_fs_xtx_tile(&G[0, 0], <size_t>N, Np, kp, &f[0], wp, j0, c,
                                    Ot, H_t, ws)
            free(ws)
        if err == 0:
            for i in prange(<Py_ssize_t>N, schedule='static'):
                for k in range(kp):
                    acc = 0.0
                    for t in range(n_threads):
                        acc = acc + H_all[<size_t>t * per_thread_elems + <size_t>k * Np + <size_t>i]
                    out[i, k] = <float>acc
    free(H_all)
    free(Ot)
    if err:
        raise MemoryError("svd_xtx_o")
    return True


cdef inline void _write_raw_all(object f, const char* buf, size_t n_bytes):
    cdef:
        Py_ssize_t total = <Py_ssize_t>n_bytes
        Py_ssize_t written = 0
        Py_ssize_t nw
        object mv, sub_mv, res
    if total <= 0:
        return
    mv = PyMemoryView_FromMemory(<char*>buf, total, PyBUF_READ)
    while written < total:
        sub_mv = mv if written == 0 else mv[written:total]
        res = f.write(sub_mv)
        if res is None:
            raise OSError("Write returned None while saving matrix")
        nw = <Py_ssize_t>res
        if nw <= 0:
            raise OSError("Short write while saving matrix")
        written += nw


cpdef void save_matrix_f6(const double[:, ::1] mat, object path):
    """
    Description:
    Writes a 2D C-contiguous float64 matrix to ``path`` in space-delimited
    ``%.6f`` ASCII format (one row per line, newline-terminated), parallelizing
    formatting across OpenMP threads in bounded-memory row chunks.

    Args:
        mat (const double[:, ::1]): 2D contiguous float64 matrix (rows x cols).
        path (str | os.PathLike): Destination file path.
    """
    if mat is None:
        raise ValueError("mat must not be None")

    cdef:
        Py_ssize_t n_rows = mat.shape[0]
        Py_ssize_t n_cols = mat.shape[1]
        int n_threads = omp.omp_get_max_threads()
        int n_workers, tid, fast_ok, var_ok
        size_t u_rows, u_cols, row_fast_bytes, target_buf, chunk_rows
        size_t row_offset, c_rows, q_rows, rem_rows, u_tid, r0, r1
        const double* mat_ptr
        char* chunk_buf = NULL
        uint8_t* worker_ok = NULL
        adm_io_buf_t* t_bufs = NULL
        Py_ssize_t nl_rem, nl_step
        bytes nl_chunk

    if n_threads < 1:
        n_threads = 1

    with open(os.fspath(path), "wb", buffering=0) as f:
        if n_rows <= 0:
            return
        if n_cols <= 0:
            nl_step = 65536 if n_rows > 65536 else n_rows
            nl_chunk = b"\n" * nl_step
            nl_rem = n_rows
            while nl_rem > 0:
                if nl_rem < nl_step:
                    nl_chunk = b"\n" * nl_rem
                    _write_raw_all(f, <const char*>nl_chunk, <size_t>nl_rem)
                    break
                _write_raw_all(f, <const char*>nl_chunk, <size_t>nl_step)
                nl_rem -= nl_step
            return

        u_rows = <size_t>n_rows
        u_cols = <size_t>n_cols
        if u_cols > (<size_t>-1) // 384:
            raise MemoryError("save_matrix_f6: column count overflow")
        row_fast_bytes = u_cols * 9
        target_buf = <size_t>(8 * 1024 * 1024)
        chunk_rows = target_buf // row_fast_bytes
        if chunk_rows < 1:
            chunk_rows = 1
        if chunk_rows > u_rows:
            chunk_rows = u_rows

        chunk_buf = <char*>malloc(chunk_rows * row_fast_bytes)
        worker_ok = <uint8_t*>malloc(<size_t>n_threads * sizeof(uint8_t))
        if chunk_buf == NULL or worker_ok == NULL:
            free(worker_ok)
            free(chunk_buf)
            raise MemoryError("save_matrix_f6: out of memory allocating I/O buffer")

        try:
            row_offset = 0
            while row_offset < u_rows:
                c_rows = u_rows - row_offset
                if c_rows > chunk_rows:
                    c_rows = chunk_rows
                mat_ptr = &mat[<Py_ssize_t>row_offset, 0]

                if n_threads == 1 or c_rows == 1:
                    with nogil:
                        fast_ok = adm_io_format_rows_fast9(mat_ptr, 0, c_rows, u_cols, chunk_buf)
                else:
                    n_workers = n_threads if <size_t>n_threads <= c_rows else <int>c_rows
                    q_rows = c_rows // <size_t>n_workers
                    rem_rows = c_rows % <size_t>n_workers
                    with nogil:
                        for tid in prange(n_workers, schedule='static'):
                            u_tid = <size_t>tid
                            r0 = u_tid * q_rows + (u_tid if u_tid < rem_rows else rem_rows)
                            r1 = r0 + q_rows + (1 if u_tid < rem_rows else 0)
                            worker_ok[tid] = <uint8_t>adm_io_format_rows_fast9(
                                mat_ptr, r0, r1, u_cols, chunk_buf
                            )
                    fast_ok = 1
                    for tid in range(n_workers):
                        if worker_ok[tid] == 0:
                            fast_ok = 0
                            break

                if fast_ok:
                    _write_raw_all(f, chunk_buf, c_rows * row_fast_bytes)
                else:
                    if t_bufs == NULL:
                        t_bufs = <adm_io_buf_t*>calloc(<size_t>n_threads, sizeof(adm_io_buf_t))
                        if t_bufs == NULL:
                            raise MemoryError("save_matrix_f6: out of memory allocating fallback buffers")
                    if n_threads == 1 or c_rows == 1:
                        with nogil:
                            var_ok = adm_io_format_rows_var(mat_ptr, 0, c_rows, u_cols, &t_bufs[0])
                        if not var_ok:
                            raise MemoryError("save_matrix_f6: out of memory formatting matrix")
                        _write_raw_all(f, t_bufs[0].data, t_bufs[0].len)
                    else:
                        n_workers = n_threads if <size_t>n_threads <= c_rows else <int>c_rows
                        q_rows = c_rows // <size_t>n_workers
                        rem_rows = c_rows % <size_t>n_workers
                        with nogil:
                            for tid in prange(n_workers, schedule='static'):
                                u_tid = <size_t>tid
                                r0 = u_tid * q_rows + (u_tid if u_tid < rem_rows else rem_rows)
                                r1 = r0 + q_rows + (1 if u_tid < rem_rows else 0)
                                worker_ok[tid] = <uint8_t>adm_io_format_rows_var(
                                    mat_ptr, r0, r1, u_cols, &t_bufs[tid]
                                )
                        for tid in range(n_workers):
                            if worker_ok[tid] == 0:
                                raise MemoryError("save_matrix_f6: out of memory formatting matrix")
                        for tid in range(n_workers):
                            if t_bufs[tid].len > 0:
                                _write_raw_all(f, t_bufs[tid].data, t_bufs[tid].len)

                row_offset += c_rows
        finally:
            if t_bufs != NULL:
                for tid in range(n_threads):
                    adm_io_buf_free(&t_bufs[tid])
                free(t_bufs)
            free(worker_ok)
            free(chunk_buf)

