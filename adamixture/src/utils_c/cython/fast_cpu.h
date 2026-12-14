/*
 * Fused CPU kernels for the packed-genotype SQP passes and the log-likelihood.
 *
 * The genotype matrix is read in its 2-bit packed form (four SNPs per byte,
 * SNP j at bits 2*(j%4) of row j/4, value 3 = missing). Each pass computes the
 * expected genotype h = P Q^T for a tile on the fly and consumes it directly:
 *
 *   Q pass   per individual: H = sum_j ts P_j P_j^T, Z = sum_j tdz P_j,
 *            A = sum_j t2 P_j, C = sum_j t2, Z0 = sum_j t2z
 *   P pass   per SNP: H = sum_i ts Q_i Q_i^T, g = sum_i tdz Q_i
 *   loglik   sum g log h + (2 - g) log(1 - h) (heterozygote constant dropped)
 *
 * The SQP passes compute in float32 (8 lanes) with float64 accumulation across
 * SNP / individual tiles; 1 - h is computed as sum_k (1 - P_k) Q_k so that it
 * keeps full relative precision when h is close to 1. The log-likelihood is
 * computed in float64 (4 lanes), as in the original kernels, with one log per
 * product of eight likelihood factors.
 *
 * Only compiled into the AVX2 + FMA and ARM64 NEON builds; elsewhere
 * adm_fast_available() returns 0 and the original kernels are used.
 */
#ifndef ADM_FAST_CPU_H
#define ADM_FAST_CPU_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define ADM_FAST 1
#define ADM_FAST_AVX2 1
#define ADM_FAST_NEON 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ADM_FAST 1
#define ADM_FAST_AVX2 0
#define ADM_FAST_NEON 1
#else
#define ADM_FAST 0
#define ADM_FAST_AVX2 0
#define ADM_FAST_NEON 0
#endif

/* Tile sizes. */
#define ADM_FQ_TILE 128   /* SNPs per Q-pass tile */
#define ADM_FQ_NB   256   /* max individuals per Q-pass block */
#define ADM_FQ_PF   4     /* genotype rows prefetched ahead in the Q pass */
#define ADM_FP_TILE 32    /* SNPs per P-pass tile */
#define ADM_FP_NI   512   /* individuals per P-pass chunk */
#define ADM_FL_TILE 64    /* SNPs per log-likelihood tile */
#define ADM_FL_KMAX 64    /* largest K of the fused log-likelihood */
#define ADM_FE_TILE 32    /* SNPs per EM tile */
#define ADM_FE_NI   ADM_FP_NI /* individuals per EM chunk (shares the P-pass kernels) */
#define ADM_FS_TILE 32    /* SNPs per SVD tile */
#define ADM_FS_NI   ADM_FP_NI /* max individuals per SVD chunk */

static inline int adm_fast_available(void) { return ADM_FAST; }

static inline size_t adm_round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }

/* Padded length of the individual axis for shared P-pass / loglik buffers. */
static inline size_t adm_fast_np(size_t N) { return adm_round_up(N, 16); }

static inline size_t adm_fq_ws_bytes(int K, int nb)
{
    size_t nbp = adm_round_up((size_t)nb, 16);
    size_t npair = (size_t)K * (K + 1) / 2;
    size_t fl = (size_t)K * nbp + 3 * (size_t)ADM_FQ_TILE * nbp + 2 * nbp
              + (size_t)ADM_FQ_TILE * (3 * K + 1 + npair) + 64;
    size_t db = (npair + 2 * (size_t)K + 2) * nbp + 16;
    return fl * sizeof(float) + db * sizeof(double) + 256;
}

static inline size_t adm_fp_ws_bytes(int K)
{
    size_t fl = 2 * (size_t)ADM_FP_TILE * K + 2 * (size_t)ADM_FP_TILE * ADM_FP_NI + 64;
    return fl * sizeof(float) + 256;
}

static inline size_t adm_fe_ws_bytes(int K)
{
    size_t fl = 2 * (size_t)ADM_FE_TILE * K + 2 * (size_t)ADM_FE_TILE * ADM_FE_NI + 64;
    return fl * sizeof(float) + 256;
}

static inline size_t adm_fs_ws_bytes(int kp)
{
    size_t t = (size_t)ADM_FS_TILE * kp > (size_t)ADM_FS_NI * kp
        ? (size_t)ADM_FS_TILE * kp : (size_t)ADM_FS_NI * kp;
    return (size_t)ADM_FS_TILE * ADM_FS_NI * sizeof(float)
         + t * sizeof(double)
         + (size_t)ADM_FS_TILE * kp * sizeof(float)
         + 256;
}

static inline size_t adm_fl_ws_bytes(void)
{
    return 64;
}

static inline void* adm_align64(void* p)
{
    return (void*)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

/* Shared SVD input: Ot[k][i] = O[i][k] (float, row length Np, zero padded). */
static void adm_fs_prepare(const float* O, size_t N, size_t Np, int kp,
                           size_t i0, size_t i1, float* Ot)
{
    for (size_t i = i0; i < i1; i++)
        for (int k = 0; k < kp; k++)
            Ot[(size_t)k * Np + i] = (i < N) ? O[i * kp + k] : 0.0f;
}

#if ADM_FAST

#if defined(_MSC_VER)
#define ADM_FI static __forceinline
#else
#define ADM_FI static inline __attribute__((always_inline))
#endif

/* Per-SNP coefficient record of the Q pass (float):
 *   [P (K) | 1 - P (K) | Pc = P - mean(P) (K) | mean(P) (1) | Pc_k Pc_l, l >= k (npair)] */
static inline int adm_fq_coef_stride(int K) { return 3 * K + 1 + K * (K + 1) / 2; }

static void adm_fq_prepare(const double* P, int K, size_t j0, size_t j1, float* coef)
{
    const int S = adm_fq_coef_stride(K);
    for (size_t j = j0; j < j1; j++) {
        const double* pj = P + j * K;
        float* rec = coef + j * S;
        double mean = 0.0;
        for (int k = 0; k < K; k++)
            mean += pj[k];
        mean /= K;
        rec[3 * K] = (float)mean;
        float* pp = rec + 3 * K + 1;
        int pr = 0;
        for (int k = 0; k < K; k++) {
            const double ck = pj[k] - mean;
            rec[k] = (float)pj[k];
            rec[K + k] = (float)(1.0 - pj[k]);
            rec[2 * K + k] = (float)ck;
            for (int k2 = k; k2 < K; k2++)
                pp[pr++] = (float)(ck * (pj[k2] - mean));
        }
    }
}

/* Shared P-pass inputs for individuals [i0, i1): Qt[k][i] and QPt[pair][i]
 * (float, row length Np, zero padded past N; the caller zeroes the padding by
 * passing i1 = Np). */
static void adm_fp_prepare(const double* Q, size_t N, size_t Np, int K,
                           size_t i0, size_t i1, float* Qt, float* QPt)
{
    for (size_t i = i0; i < i1; i++) {
        int pr = 0;
        if (i < N) {
            const double* qi = Q + i * K;
            for (int k = 0; k < K; k++) {
                Qt[(size_t)k * Np + i] = (float)qi[k];
                for (int k2 = k; k2 < K; k2++)
                    QPt[(size_t)(pr++) * Np + i] = (float)(qi[k] * qi[k2]);
            }
        } else {
            for (int k = 0; k < K; k++) {
                Qt[(size_t)k * Np + i] = 0.0f;
                for (int k2 = k; k2 < K; k2++)
                    QPt[(size_t)(pr++) * Np + i] = 0.0f;
            }
        }
    }
}

/* Shared loglik input for individuals [i0, i1) (multiples of 4): Q interleaved
 * by groups of four individuals, Qt4[i / 4][k][i % 4] (float64, zero padded
 * past N up to Np). */
static void adm_fl_prepare(const double* Q, size_t N, size_t Np, int K,
                           size_t i0, size_t i1, double* Qt4)
{
    (void)Np;
    for (size_t i = i0; i < i1; i++)
        for (int k = 0; k < K; k++)
            Qt4[(i >> 2) * 4 * K + 4 * (size_t)k + (i & 3)] = (i < N) ? Q[i * K + k] : 0.0;
}

/* Shared EM input: Qt[k][i] (float, row length Np, zero padded past N). */
static void adm_fe_prepare(const double* Q, size_t N, size_t Np, int K,
                           size_t i0, size_t i1, float* Qt)
{
    for (size_t i = i0; i < i1; i++)
        for (int k = 0; k < K; k++)
            Qt[(size_t)k * Np + i] = (i < N) ? (float)Q[i * K + k] : 0.0f;
}

#if ADM_FAST_AVX2

#include <immintrin.h>

/* Genotypes of 8 consecutive individuals (one byte each); lanes past `avail`
 * read as missing. */
ADM_FI __m256i adm_load_g8(const uint8_t* p, ptrdiff_t avail)
{
    if (avail >= 8)
        return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
    uint8_t buf[8];
    memset(buf, 0xFF, sizeof(buf));
    if (avail > 0)
        memcpy(buf, p, (size_t)avail);
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)buf));
}

ADM_FI __m256i adm_load_g4(const uint8_t* p, ptrdiff_t avail)
{
    int32_t w;
    if (avail >= 4) {
        memcpy(&w, p, 4);
    } else {
        uint8_t buf[4];
        memset(buf, 0xFF, sizeof(buf));
        if (avail > 0)
            memcpy(buf, p, (size_t)avail);
        memcpy(&w, buf, 4);
    }
    return _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(w));
}

/* Per-entry SQP terms from genotype code u (0..3), h and 1 - h. */
ADM_FI void adm_sqp_terms(__m256i u, __m256 h, __m256 om,
                          __m256* ts, __m256* tdz, __m256* t2, __m256* t2z)
{
    const __m256i three = _mm256_set1_epi32(3);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 lo = _mm256_set1_ps(1e-10f);
    __m256 miss = _mm256_castsi256_ps(_mm256_cmpeq_epi32(u, three));
    __m256 g = _mm256_cvtepi32_ps(u);
    __m256 tg = _mm256_sub_ps(two, g);
    h = _mm256_max_ps(h, lo);
    om = _mm256_max_ps(om, lo);
    __m256 x = _mm256_mul_ps(h, om);
    __m256 r = _mm256_rcp_ps(x);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, two));
    __m256 a = _mm256_andnot_ps(miss, _mm256_mul_ps(h, r));   /* 1 / (1 - h) */
    __m256 b = _mm256_andnot_ps(miss, _mm256_mul_ps(om, r));  /* 1 / h */
    __m256 gb = _mm256_mul_ps(g, b);
    __m256 vz = _mm256_mul_ps(tg, a);                         /* (2 - g) / (1 - h) */
    __m256 v2 = _mm256_mul_ps(vz, a);                         /* (2 - g) / (1 - h)^2 */
    *tdz = _mm256_sub_ps(gb, vz);
    *ts = _mm256_fmadd_ps(gb, b, v2);
    *t2 = v2;
    *t2z = vz;
}

/* ---------------------------------------------------------------- Q pass */

ADM_FI void adm_fq_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t nrows,
                          size_t j0, int c, size_t ib, int nb, int nbp,
                          const float* __restrict rec, int S, const float* __restrict Qt,
                          float* __restrict ts, float* __restrict tdz, float* __restrict wt,
                          float* __restrict Cf, float* __restrict Z0f)
{
    const __m256i three = _mm256_set1_epi32(3);
    const int nv = nbp >> 3;
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        if ((j & 3) == 0 && (j >> 2) + ADM_FQ_PF < nrows) {
            /* Rows are N bytes apart: fetch the block's bytes a few rows ahead. */
            const char* pf = (const char*)(G + ((j >> 2) + ADM_FQ_PF) * N + ib);
            for (int o = 0; o < nb; o += 64)
                _mm_prefetch(pf + o, _MM_HINT_T0);
            _mm_prefetch(pf + nb - 1, _MM_HINT_T0);
        }
        const uint8_t* grow = G + (j >> 2) * N + ib;
        const __m128i sh = _mm_cvtsi32_si128((int)((j & 3) << 1));
        const float* pj = rec + (size_t)r * S;
        const float* pcj = pj + K;
        const __m256 pb = _mm256_broadcast_ss(pj + 3 * K);
        float* tsr = ts + (size_t)r * nbp;
        float* tdr = tdz + (size_t)r * nbp;
        float* wtr = wt + (size_t)r * nbp;
        for (int v = 0; v < nv; v++) {
            __m256 h = _mm256_setzero_ps(), om = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) {
                __m256 q = _mm256_loadu_ps(Qt + (size_t)k * nbp + 8 * v);
                h = _mm256_fmadd_ps(_mm256_broadcast_ss(pj + k), q, h);
                om = _mm256_fmadd_ps(_mm256_broadcast_ss(pcj + k), q, om);
            }
            __m256i u = _mm256_and_si256(
                _mm256_srl_epi32(adm_load_g8(grow + 8 * v, (ptrdiff_t)nb - 8 * v), sh), three);
            __m256 vts, vtdz, vt2, vt2z;
            adm_sqp_terms(u, h, om, &vts, &vtdz, &vt2, &vt2z);
            /* Centred form (see adm_fq_block): w = ts pbar - t2,
             * c += ts pbar^2 - 2 t2 pbar + t2, z0 += tdz pbar + t2z. */
            const __m256 vw = _mm256_fmsub_ps(vts, pb, vt2);
            _mm256_storeu_ps(tsr + 8 * v, vts);
            _mm256_storeu_ps(tdr + 8 * v, vtdz);
            _mm256_storeu_ps(wtr + 8 * v, vw);
            _mm256_storeu_ps(Cf + 8 * v, _mm256_add_ps(_mm256_loadu_ps(Cf + 8 * v),
                                                       _mm256_fmadd_ps(pb, _mm256_sub_ps(vw, vt2), vt2)));
            _mm256_storeu_ps(Z0f + 8 * v, _mm256_add_ps(_mm256_loadu_ps(Z0f + 8 * v),
                                                        _mm256_fmadd_ps(vtdz, pb, vt2z)));
        }
    }
}

/* out[r][0:16] += sum_j coef[j][r] * B[j][0:16] for r < R (float within the
 * tile, added to the float64 rows). */
ADM_FI void adm_mk_nn(const int R, int c, const float* __restrict coef, int ldc,
                      const float* __restrict B, int ldb, double* __restrict out, int ldo)
{
    __m256 acc[6][2];
    for (int r = 0; r < R; r++) {
        acc[r][0] = _mm256_setzero_ps();
        acc[r][1] = _mm256_setzero_ps();
    }
    for (int j = 0; j < c; j++) {
        const __m256 b0 = _mm256_loadu_ps(B + (size_t)j * ldb);
        const __m256 b1 = _mm256_loadu_ps(B + (size_t)j * ldb + 8);
        const float* cj = coef + (size_t)j * ldc;
        for (int r = 0; r < R; r++) {
            const __m256 a = _mm256_broadcast_ss(cj + r);
            acc[r][0] = _mm256_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    for (int r = 0; r < R; r++) {
        double* o = out + (size_t)r * ldo;
        for (int h = 0; h < 2; h++) {
            __m256d lo4 = _mm256_cvtps_pd(_mm256_castps256_ps128(acc[r][h]));
            __m256d hi4 = _mm256_cvtps_pd(_mm256_extractf128_ps(acc[r][h], 1));
            _mm256_storeu_pd(o + 8 * h, _mm256_add_pd(_mm256_loadu_pd(o + 8 * h), lo4));
            _mm256_storeu_pd(o + 8 * h + 4, _mm256_add_pd(_mm256_loadu_pd(o + 8 * h + 4), hi4));
        }
    }
}

/* ---------------------------------------------------------------- P pass */

ADM_FI void adm_fp_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                          size_t j0, int c, size_t i0, int n,
                          const float* __restrict Pf, const float* __restrict Pcf,
                          const float* __restrict Qt, float* __restrict ts, float* __restrict tdz)
{
    const __m256i three = _mm256_set1_epi32(3);
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const __m128i sh = _mm_cvtsi32_si128((int)((j & 3) << 1));
        const float* pj = Pf + (size_t)r * K;
        const float* pcj = Pcf + (size_t)r * K;
        float* tsr = ts + (size_t)r * ADM_FP_NI;
        float* tdr = tdz + (size_t)r * ADM_FP_NI;
        const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
        for (int v = 0; v < n; v += 8) {
            __m256 h = _mm256_setzero_ps(), om = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) {
                __m256 q = _mm256_loadu_ps(Qt + (size_t)k * Np + i0 + v);
                h = _mm256_fmadd_ps(_mm256_broadcast_ss(pj + k), q, h);
                om = _mm256_fmadd_ps(_mm256_broadcast_ss(pcj + k), q, om);
            }
            __m256i u = _mm256_and_si256(
                _mm256_srl_epi32(adm_load_g8(grow + v, avail0 - v), sh), three);
            __m256 vts, vtdz, vt2, vt2z;
            adm_sqp_terms(u, h, om, &vts, &vtdz, &vt2, &vt2z);
            _mm256_storeu_ps(tsr + v, vts);
            _mm256_storeu_ps(tdr + v, vtdz);
        }
    }
}

ADM_FI float adm_hsum8(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

/* out[s][r] += sum_i X[s][i] * Y[r][i] for s < RS (<= 2), r < RC (<= 6). */
ADM_FI void adm_mk_nt(const int RS, const int RC, int n,
                      const float* __restrict X, int ldx,
                      const float* __restrict Y, size_t ldy,
                      double* __restrict out, int ldo)
{
    __m256 acc[2][6];
    for (int c = 0; c < RC; c++) {
        acc[0][c] = _mm256_setzero_ps();
        acc[1][c] = _mm256_setzero_ps();
    }
    for (int i = 0; i < n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(X + i);
        const __m256 x1 = (RS > 1) ? _mm256_loadu_ps(X + ldx + i) : _mm256_setzero_ps();
        for (int c = 0; c < RC; c++) {
            const __m256 y = _mm256_loadu_ps(Y + (size_t)c * ldy + i);
            acc[0][c] = _mm256_fmadd_ps(x0, y, acc[0][c]);
            if (RS > 1)
                acc[1][c] = _mm256_fmadd_ps(x1, y, acc[1][c]);
        }
    }
    for (int s = 0; s < RS; s++)
        for (int c = 0; c < RC; c++)
            out[(size_t)s * ldo + c] += (double)adm_hsum8(acc[s][c]);
}

#define ADM_MKNT_ROWS(RS, RC) \
    adm_mk_nt(RS, RC, n, X + (size_t)s * ADM_FP_NI, ADM_FP_NI, Yr, ldy, out + (size_t)s * ldo + r, ldo)

static void adm_fp_stage2(int c, int rows, int n, const float* X, const float* Y, size_t ldy,
                          double* out, int ldo)
{
    for (int r = 0; r < rows; r += 6) {
        const int rc = (rows - r) < 6 ? (rows - r) : 6;
        const float* Yr = Y + (size_t)r * ldy;
        int s = 0;
        for (; s + 2 <= c; s += 2) {
            switch (rc) {
            case 6: ADM_MKNT_ROWS(2, 6); break;
            case 5: ADM_MKNT_ROWS(2, 5); break;
            case 4: ADM_MKNT_ROWS(2, 4); break;
            case 3: ADM_MKNT_ROWS(2, 3); break;
            case 2: ADM_MKNT_ROWS(2, 2); break;
            default: ADM_MKNT_ROWS(2, 1); break;
            }
        }
        if (s < c) {
            switch (rc) {
            case 6: ADM_MKNT_ROWS(1, 6); break;
            case 5: ADM_MKNT_ROWS(1, 5); break;
            case 4: ADM_MKNT_ROWS(1, 4); break;
            case 3: ADM_MKNT_ROWS(1, 3); break;
            case 2: ADM_MKNT_ROWS(1, 2); break;
            default: ADM_MKNT_ROWS(1, 1); break;
            }
        }
    }
}

#undef ADM_MKNT_ROWS

/* -------------------------------------------------------- log-likelihood */

/* Natural log of 4 positive normal doubles (fdlibm's e_log.c reduction and
 * minimax polynomial, < 1 ulp before reassociation). */
ADM_FI __m256d adm_log4_pd(__m256d x)
{
    const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0), half = _mm256_set1_pd(0.5);
    const __m256i bits = _mm256_castpd_si256(x);
    __m256i e = _mm256_srli_epi64(bits, 52);
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
        _mm256_set1_epi64x(0x3FF0000000000000LL)));
    const __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730951), _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, half), big);
    e = _mm256_sub_epi64(e, _mm256_castpd_si256(big));
    const __m256d k = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_add_epi64(e, _mm256_set1_epi64x(0x4330000000000000LL))),
        _mm256_set1_pd(4503599627371519.0));  /* 2^52 + 1023 */
    const __m256d f = _mm256_sub_pd(m, one);
    const __m256d s = _mm256_div_pd(f, _mm256_add_pd(two, f));
    const __m256d z = _mm256_mul_pd(s, s);
    const __m256d w = _mm256_mul_pd(z, z);
    __m256d t1 = _mm256_fmadd_pd(w, _mm256_set1_pd(1.531383769920937332e-01), _mm256_set1_pd(2.222219843214978396e-01));
    t1 = _mm256_fmadd_pd(w, t1, _mm256_set1_pd(3.999999999940941908e-01));
    t1 = _mm256_mul_pd(w, t1);
    __m256d t2 = _mm256_fmadd_pd(w, _mm256_set1_pd(1.479819860511658591e-01), _mm256_set1_pd(1.818357216161805012e-01));
    t2 = _mm256_fmadd_pd(w, t2, _mm256_set1_pd(2.857142874366239149e-01));
    t2 = _mm256_fmadd_pd(w, t2, _mm256_set1_pd(6.666666666666735130e-01));
    t2 = _mm256_mul_pd(z, t2);
    const __m256d R = _mm256_add_pd(t1, t2);
    const __m256d hfsq = _mm256_mul_pd(half, _mm256_mul_pd(f, f));
    /* k*ln2_hi - ((hfsq - (s*(hfsq+R) + k*ln2_lo)) - f) */
    const __m256d inner = _mm256_fmadd_pd(k, _mm256_set1_pd(1.90821492927058770002e-10),
                                          _mm256_mul_pd(s, _mm256_add_pd(hfsq, R)));
    return _mm256_fmsub_pd(k, _mm256_set1_pd(6.93147180369123816490e-01),
                           _mm256_sub_pd(_mm256_sub_pd(hfsq, inner), f));
}

/* Likelihood factor of one SNP for 4 individuals: (1-h)^2, h(1-h), h^2 or 1
 * (missing) for genotype 0, 1, 2, 3. The genotype bits b0, b1 of the SNP are
 * moved into the sign bit: x = b1 ? h : 1-h, y = (b0|b1) ? h : 1-h, f = x y,
 * and f = 1 when b0 & b1. */
#define ADM_FL_FACTOR(S, PJ)                                                        \
    do {                                                                            \
        __m256d h = _mm256_setzero_pd();                                            \
        for (int k = 0; k < K; k++)                                                 \
            h = _mm256_fmadd_pd(_mm256_broadcast_sd((PJ) + k), q[k], h);            \
        h = _mm256_max_pd(_mm256_min_pd(h, hi), lo);                                \
        const __m256d omh = _mm256_sub_pd(one, h);                                  \
        const __m256d x = _mm256_blendv_pd(omh, h,                                  \
            _mm256_castsi256_pd(_mm256_slli_epi64(raw, 62 - 2 * (S))));             \
        const __m256d y = _mm256_blendv_pd(omh, h,                                  \
            _mm256_castsi256_pd(_mm256_slli_epi64(ry, 63 - 2 * (S))));              \
        const __m256d f = _mm256_blendv_pd(_mm256_mul_pd(x, y), one,                \
            _mm256_castsi256_pd(_mm256_slli_epi64(rm, 63 - 2 * (S))));              \
        prod = _mm256_mul_pd(prod, f);                                              \
    } while (0)

/* Log-likelihood of SNPs [j0, j0 + c), j0 a multiple of 4. Each vector of four
 * individuals keeps its Q values in registers over the tile; the factors of
 * eight SNPs (each >= 1e-30) are multiplied before one log. */
ADM_FI double adm_fl_kernel(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                            const double* __restrict P, size_t j0, int c,
                            const double* __restrict Qt4)
{
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d lo = _mm256_set1_pd(1e-15), hi = _mm256_set1_pd(1.0 - 1e-15);
    const int nrow = (c + 3) >> 2;
    const uint8_t* g0 = G + (j0 >> 2) * N;
    const double* P0 = P + j0 * K;
    __m256d acc = _mm256_setzero_pd();
    for (size_t i = 0; i < Np; i += 4) {
        __m256d q[ADM_FL_KMAX];
        const double* qb = Qt4 + i * K;
        for (int k = 0; k < K; k++)
            q[k] = _mm256_loadu_pd(qb + 4 * k);
        const ptrdiff_t avail = (ptrdiff_t)N - (ptrdiff_t)i;
        for (int rp = 0; rp < nrow; rp += 2) {
            __m256d prod = one;
            const int rend = (rp + 2) < nrow ? (rp + 2) : nrow;
            for (int row = rp; row < rend; row++) {
                const __m256i raw = adm_load_g4(g0 + (size_t)row * N + i, avail);
                const __m256i r1 = _mm256_srli_epi64(raw, 1);
                const __m256i ry = _mm256_or_si256(raw, r1);
                const __m256i rm = _mm256_and_si256(raw, r1);
                const double* pr = P0 + (size_t)row * 4 * K;
                const int ns = c - 4 * row;
                if (ns >= 4) {
                    ADM_FL_FACTOR(0, pr);
                    ADM_FL_FACTOR(1, pr + K);
                    ADM_FL_FACTOR(2, pr + 2 * K);
                    ADM_FL_FACTOR(3, pr + 3 * K);
                } else {
                    ADM_FL_FACTOR(0, pr);
                    if (ns > 1) ADM_FL_FACTOR(1, pr + K);
                    if (ns > 2) ADM_FL_FACTOR(2, pr + 2 * K);
                }
            }
            acc = _mm256_add_pd(acc, adm_log4_pd(prod));
        }
    }
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}

#undef ADM_FL_FACTOR

/* Vector log of n doubles (n multiple of 4); used by the accuracy test. */
static void adm_log_array(const double* x, double* y, size_t n)
{
    for (size_t i = 0; i + 4 <= n; i += 4)
        _mm256_storeu_pd(y + i, adm_log4_pd(_mm256_loadu_pd(x + i)));
}

/* ---------------------------------------------------------------- EM pass */

/* EM terms a = g / h and b = (2 - g) / (1 - h) (0 when missing). */
ADM_FI void adm_fe_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                          size_t j0, int c, size_t i0, int n,
                          const float* __restrict Pf, const float* __restrict Pcf,
                          const float* __restrict Qt, float* __restrict at, float* __restrict bt)
{
    const __m256i three = _mm256_set1_epi32(3);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 lo = _mm256_set1_ps(1e-10f);
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const __m128i sh = _mm_cvtsi32_si128((int)((j & 3) << 1));
        const float* pj = Pf + (size_t)r * K;
        const float* pcj = Pcf + (size_t)r * K;
        float* ar = at + (size_t)r * ADM_FE_NI;
        float* br = bt + (size_t)r * ADM_FE_NI;
        const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
        for (int v = 0; v < n; v += 8) {
            __m256 h = _mm256_setzero_ps(), om = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) {
                __m256 q = _mm256_loadu_ps(Qt + (size_t)k * Np + i0 + v);
                h = _mm256_fmadd_ps(_mm256_broadcast_ss(pj + k), q, h);
                om = _mm256_fmadd_ps(_mm256_broadcast_ss(pcj + k), q, om);
            }
            const __m256i u = _mm256_and_si256(
                _mm256_srl_epi32(adm_load_g8(grow + v, avail0 - v), sh), three);
            const __m256 miss = _mm256_castsi256_ps(_mm256_cmpeq_epi32(u, three));
            const __m256 g = _mm256_cvtepi32_ps(u);
            h = _mm256_max_ps(h, lo);
            om = _mm256_max_ps(om, lo);
            const __m256 x = _mm256_mul_ps(h, om);
            __m256 rr = _mm256_rcp_ps(x);
            rr = _mm256_mul_ps(rr, _mm256_fnmadd_ps(x, rr, two));
            const __m256 ih = _mm256_andnot_ps(miss, _mm256_mul_ps(om, rr));  /* 1 / h */
            const __m256 io = _mm256_andnot_ps(miss, _mm256_mul_ps(h, rr));   /* 1 / (1 - h) */
            _mm256_storeu_ps(ar + v, _mm256_mul_ps(g, ih));
            _mm256_storeu_ps(br + v, _mm256_mul_ps(_mm256_sub_ps(two, g), io));
        }
    }
}

/* ------------------------------------------------------------ SVD passes */

/* X[r][v] = (g - 2 f_j) w_j (0 when missing or past N) for SNPs j = j0 + r,
 * r < c, and individuals i0 + v, v < n (row stride ADM_FS_NI). w == NULL: 1. */
ADM_FI void adm_fs_decode(const uint8_t* __restrict G, size_t N, size_t j0, int c,
                          size_t i0, int n, const float* __restrict f,
                          const float* __restrict w, float* __restrict X)
{
    const __m256i three = _mm256_set1_epi32(3);
    const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const __m128i sh = _mm_cvtsi32_si128((int)((j & 3) << 1));
        const __m256 u = _mm256_set1_ps(2.0f * f[j]);
        const __m256 s = _mm256_set1_ps(w ? w[j] : 1.0f);
        float* xr = X + (size_t)r * ADM_FS_NI;
        for (int v = 0; v < n; v += 8) {
            const __m256i g = _mm256_and_si256(
                _mm256_srl_epi32(adm_load_g8(grow + v, avail0 - v), sh), three);
            const __m256 miss = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, three));
            const __m256 x = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(g), u), s);
            _mm256_storeu_ps(xr + v, _mm256_andnot_ps(miss, x));
        }
    }
}

#elif ADM_FAST_NEON

#include <arm_neon.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define ADM_PREFETCH_T0(p) __prefetch((const void*)(p))
#else
#define ADM_PREFETCH_T0(p) __builtin_prefetch((const void*)(p), 0, 3)
#endif

/* Genotypes of 8 consecutive individuals (one byte each), shifted to the 2-bit
 * field of SNP j and widened to two uint32x4_t vectors; lanes past `avail` read
 * as missing (3). */
ADM_FI void adm_load_g8_neon(const uint8_t* p, ptrdiff_t avail, int8x8_t sh_neg,
                             uint32x4_t* u0, uint32x4_t* u1)
{
    uint8x8_t b8;
    if (avail >= 8) {
        b8 = vld1_u8(p);
    } else {
        uint8_t buf[8];
        memset(buf, 0xFF, sizeof(buf));
        if (avail > 0)
            memcpy(buf, p, (size_t)avail);
        b8 = vld1_u8(buf);
    }
    const uint8x8_t g8 = vand_u8(vshl_u8(b8, sh_neg), vdup_n_u8(3));
    const uint16x8_t g16 = vmovl_u8(g8);
    *u0 = vmovl_u16(vget_low_u16(g16));
    *u1 = vmovl_u16(vget_high_u16(g16));
}

/* Raw 4-SNP bytes of 4 consecutive individuals widened to two uint64x2_t
 * vectors; lanes past `avail` read as 0xFF (missing on all 4 SNPs). */
ADM_FI void adm_load_g4_neon(const uint8_t* p, ptrdiff_t avail,
                             uint64x2_t* raw0, uint64x2_t* raw1)
{
    uint32_t w;
    if (avail >= 4) {
        memcpy(&w, p, 4);
    } else {
        uint8_t buf[4];
        memset(buf, 0xFF, sizeof(buf));
        if (avail > 0)
            memcpy(buf, p, (size_t)avail);
        memcpy(&w, buf, 4);
    }
    const uint16x4_t u16 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
    const uint32x4_t u32 = vmovl_u16(u16);
    *raw0 = vmovl_u32(vget_low_u32(u32));
    *raw1 = vmovl_u32(vget_high_u32(u32));
}

/* Per-entry SQP terms from genotype code u (0..3), h and 1 - h (4 lanes). */
ADM_FI void adm_sqp_terms4(uint32x4_t u, float32x4_t h, float32x4_t om,
                           float32x4_t* ts, float32x4_t* tdz,
                           float32x4_t* t2, float32x4_t* t2z)
{
    const uint32x4_t three = vdupq_n_u32(3);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t lo = vdupq_n_f32(1e-10f);
    const uint32x4_t miss = vceqq_u32(u, three);
    const float32x4_t g = vcvtq_f32_u32(u);
    const float32x4_t tg = vsubq_f32(two, g);
    h = vmaxq_f32(h, lo);
    om = vmaxq_f32(om, lo);
    const float32x4_t x = vmulq_f32(h, om);
    const float32x4_t r = vdivq_f32(one, x);
    const float32x4_t a = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(h, r)), miss));
    const float32x4_t b = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(om, r)), miss));
    const float32x4_t gb = vmulq_f32(g, b);
    const float32x4_t vz = vmulq_f32(tg, a);
    const float32x4_t v2 = vmulq_f32(vz, a);
    *tdz = vsubq_f32(gb, vz);
    *ts = vfmaq_f32(v2, gb, b);
    *t2 = v2;
    *t2z = vz;
}

/* ---------------------------------------------------------------- Q pass */

ADM_FI void adm_fq_emit4(uint32x4_t u, float32x4_t h, float32x4_t om, float32x4_t pb,
                         float* tsr, float* tdr, float* wtr, float* cf, float* z0f)
{
    float32x4_t vts, vtdz, vt2, vt2z;
    adm_sqp_terms4(u, h, om, &vts, &vtdz, &vt2, &vt2z);
    const float32x4_t vw = vfmaq_f32(vnegq_f32(vt2), vts, pb);
    vst1q_f32(tsr, vts);
    vst1q_f32(tdr, vtdz);
    vst1q_f32(wtr, vw);
    vst1q_f32(cf, vaddq_f32(vld1q_f32(cf), vfmaq_f32(vt2, pb, vsubq_f32(vw, vt2))));
    vst1q_f32(z0f, vaddq_f32(vld1q_f32(z0f), vfmaq_f32(vt2z, vtdz, pb)));
}

ADM_FI void adm_fq_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t nrows,
                          size_t j0, int c, size_t ib, int nb, int nbp,
                          const float* __restrict rec, int S, const float* __restrict Qt,
                          float* __restrict ts, float* __restrict tdz, float* __restrict wt,
                          float* __restrict Cf, float* __restrict Z0f)
{
    int r = 0;
    for (; r + 2 <= c; r += 2) {
        const size_t jA = j0 + (size_t)r;
        const size_t jB = jA + 1;
        if (((jA & 3) == 0 || (jB & 3) == 0) && (jB >> 2) + ADM_FQ_PF < nrows) {
            const char* pf = (const char*)(G + ((jB >> 2) + ADM_FQ_PF) * N + ib);
            for (int o = 0; o < nb; o += 64)
                ADM_PREFETCH_T0(pf + o);
            ADM_PREFETCH_T0(pf + nb - 1);
        }
        const uint8_t* growA = G + (jA >> 2) * N + ib;
        const uint8_t* growB = G + (jB >> 2) * N + ib;
        const int8x8_t shA = vdup_n_s8((int8_t)(-((int)((jA & 3) << 1))));
        const int8x8_t shB = vdup_n_s8((int8_t)(-((int)((jB & 3) << 1))));
        const float* pjA = rec + (size_t)r * S;
        const float* pcjA = pjA + K;
        const float* pjB = rec + (size_t)(r + 1) * S;
        const float* pcjB = pjB + K;
        const float32x4_t pbA = vdupq_n_f32(pjA[3 * K]);
        const float32x4_t pbB = vdupq_n_f32(pjB[3 * K]);
        float* tsrA = ts + (size_t)r * nbp;
        float* tdrA = tdz + (size_t)r * nbp;
        float* wtrA = wt + (size_t)r * nbp;
        float* tsrB = tsrA + nbp;
        float* tdrB = tdrA + nbp;
        float* wtrB = wtrA + nbp;
        for (int v = 0; v < nbp; v += 16) {
            float32x4_t hA0 = vdupq_n_f32(0.0f), hA1 = vdupq_n_f32(0.0f);
            float32x4_t hA2 = vdupq_n_f32(0.0f), hA3 = vdupq_n_f32(0.0f);
            float32x4_t omA0 = vdupq_n_f32(0.0f), omA1 = vdupq_n_f32(0.0f);
            float32x4_t omA2 = vdupq_n_f32(0.0f), omA3 = vdupq_n_f32(0.0f);
            float32x4_t hB0 = vdupq_n_f32(0.0f), hB1 = vdupq_n_f32(0.0f);
            float32x4_t hB2 = vdupq_n_f32(0.0f), hB3 = vdupq_n_f32(0.0f);
            float32x4_t omB0 = vdupq_n_f32(0.0f), omB1 = vdupq_n_f32(0.0f);
            float32x4_t omB2 = vdupq_n_f32(0.0f), omB3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * nbp + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t q2 = vld1q_f32(qk + 8);
                const float32x4_t q3 = vld1q_f32(qk + 12);
                const float32x4_t pA = vdupq_n_f32(pjA[k]), pcA = vdupq_n_f32(pcjA[k]);
                const float32x4_t pB = vdupq_n_f32(pjB[k]), pcB = vdupq_n_f32(pcjB[k]);
                hA0 = vfmaq_f32(hA0, pA, q0); hA1 = vfmaq_f32(hA1, pA, q1);
                hA2 = vfmaq_f32(hA2, pA, q2); hA3 = vfmaq_f32(hA3, pA, q3);
                omA0 = vfmaq_f32(omA0, pcA, q0); omA1 = vfmaq_f32(omA1, pcA, q1);
                omA2 = vfmaq_f32(omA2, pcA, q2); omA3 = vfmaq_f32(omA3, pcA, q3);
                hB0 = vfmaq_f32(hB0, pB, q0); hB1 = vfmaq_f32(hB1, pB, q1);
                hB2 = vfmaq_f32(hB2, pB, q2); hB3 = vfmaq_f32(hB3, pB, q3);
                omB0 = vfmaq_f32(omB0, pcB, q0); omB1 = vfmaq_f32(omB1, pcB, q1);
                omB2 = vfmaq_f32(omB2, pcB, q2); omB3 = vfmaq_f32(omB3, pcB, q3);
            }
            uint32x4_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
            adm_load_g8_neon(growA + v,     (ptrdiff_t)nb - v,     shA, &uA0, &uA1);
            adm_load_g8_neon(growA + v + 8, (ptrdiff_t)nb - v - 8, shA, &uA2, &uA3);
            adm_load_g8_neon(growB + v,     (ptrdiff_t)nb - v,     shB, &uB0, &uB1);
            adm_load_g8_neon(growB + v + 8, (ptrdiff_t)nb - v - 8, shB, &uB2, &uB3);
            adm_fq_emit4(uA0, hA0, omA0, pbA, tsrA + v,      tdrA + v,      wtrA + v,      Cf + v,      Z0f + v);
            adm_fq_emit4(uA1, hA1, omA1, pbA, tsrA + v + 4,  tdrA + v + 4,  wtrA + v + 4,  Cf + v + 4,  Z0f + v + 4);
            adm_fq_emit4(uA2, hA2, omA2, pbA, tsrA + v + 8,  tdrA + v + 8,  wtrA + v + 8,  Cf + v + 8,  Z0f + v + 8);
            adm_fq_emit4(uA3, hA3, omA3, pbA, tsrA + v + 12, tdrA + v + 12, wtrA + v + 12, Cf + v + 12, Z0f + v + 12);
            adm_fq_emit4(uB0, hB0, omB0, pbB, tsrB + v,      tdrB + v,      wtrB + v,      Cf + v,      Z0f + v);
            adm_fq_emit4(uB1, hB1, omB1, pbB, tsrB + v + 4,  tdrB + v + 4,  wtrB + v + 4,  Cf + v + 4,  Z0f + v + 4);
            adm_fq_emit4(uB2, hB2, omB2, pbB, tsrB + v + 8,  tdrB + v + 8,  wtrB + v + 8,  Cf + v + 8,  Z0f + v + 8);
            adm_fq_emit4(uB3, hB3, omB3, pbB, tsrB + v + 12, tdrB + v + 12, wtrB + v + 12, Cf + v + 12, Z0f + v + 12);
        }
    }
    if (r < c) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + ib;
        const int8x8_t sh_neg = vdup_n_s8((int8_t)(-((int)((j & 3) << 1))));
        const float* pj = rec + (size_t)r * S;
        const float* pcj = pj + K;
        const float32x4_t pb = vdupq_n_f32(pj[3 * K]);
        float* tsr = ts + (size_t)r * nbp;
        float* tdr = tdz + (size_t)r * nbp;
        float* wtr = wt + (size_t)r * nbp;
        for (int v = 0; v < nbp; v += 8) {
            float32x4_t h0 = vdupq_n_f32(0.0f), h1 = vdupq_n_f32(0.0f);
            float32x4_t om0 = vdupq_n_f32(0.0f), om1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * nbp + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t pk = vdupq_n_f32(pj[k]);
                const float32x4_t pck = vdupq_n_f32(pcj[k]);
                h0 = vfmaq_f32(h0, pk, q0);
                h1 = vfmaq_f32(h1, pk, q1);
                om0 = vfmaq_f32(om0, pck, q0);
                om1 = vfmaq_f32(om1, pck, q1);
            }
            uint32x4_t u0, u1;
            adm_load_g8_neon(grow + v, (ptrdiff_t)nb - v, sh_neg, &u0, &u1);
            adm_fq_emit4(u0, h0, om0, pb, tsr + v,     tdr + v,     wtr + v,     Cf + v,     Z0f + v);
            adm_fq_emit4(u1, h1, om1, pb, tsr + v + 4, tdr + v + 4, wtr + v + 4, Cf + v + 4, Z0f + v + 4);
        }
    }
}

ADM_FI void adm_mk_nn(const int R, int c, const float* __restrict coef, int ldc,
                      const float* __restrict B, int ldb, double* __restrict out, int ldo)
{
    float32x4_t acc[6][4];
    for (int r = 0; r < R; r++) {
        acc[r][0] = vdupq_n_f32(0.0f);
        acc[r][1] = vdupq_n_f32(0.0f);
        acc[r][2] = vdupq_n_f32(0.0f);
        acc[r][3] = vdupq_n_f32(0.0f);
    }
    for (int j = 0; j < c; j++) {
        const float* bj = B + (size_t)j * ldb;
        const float32x4_t b0 = vld1q_f32(bj);
        const float32x4_t b1 = vld1q_f32(bj + 4);
        const float32x4_t b2 = vld1q_f32(bj + 8);
        const float32x4_t b3 = vld1q_f32(bj + 12);
        const float* cj = coef + (size_t)j * ldc;
        for (int r = 0; r < R; r++) {
            const float32x4_t a = vdupq_n_f32(cj[r]);
            acc[r][0] = vfmaq_f32(acc[r][0], a, b0);
            acc[r][1] = vfmaq_f32(acc[r][1], a, b1);
            acc[r][2] = vfmaq_f32(acc[r][2], a, b2);
            acc[r][3] = vfmaq_f32(acc[r][3], a, b3);
        }
    }
    for (int r = 0; r < R; r++) {
        double* o = out + (size_t)r * ldo;
        for (int q = 0; q < 4; q++) {
            const float64x2_t d_lo = vcvt_f64_f32(vget_low_f32(acc[r][q]));
            const float64x2_t d_hi = vcvt_f64_f32(vget_high_f32(acc[r][q]));
            vst1q_f64(o + 4 * q,     vaddq_f64(vld1q_f64(o + 4 * q),     d_lo));
            vst1q_f64(o + 4 * q + 2, vaddq_f64(vld1q_f64(o + 4 * q + 2), d_hi));
        }
    }
}

/* ---------------------------------------------------------------- P pass */

ADM_FI void adm_fp_emit4(uint32x4_t u, float32x4_t h, float32x4_t om,
                         float* tsr, float* tdr)
{
    float32x4_t vts, vtdz, vt2, vt2z;
    adm_sqp_terms4(u, h, om, &vts, &vtdz, &vt2, &vt2z);
    vst1q_f32(tsr, vts);
    vst1q_f32(tdr, vtdz);
}

ADM_FI void adm_fp_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                          size_t j0, int c, size_t i0, int n,
                          const float* __restrict Pf, const float* __restrict Pcf,
                          const float* __restrict Qt, float* __restrict ts, float* __restrict tdz)
{
    const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
    int r = 0;
    for (; r + 2 <= c; r += 2) {
        const size_t jA = j0 + (size_t)r;
        const size_t jB = jA + 1;
        const uint8_t* growA = G + (jA >> 2) * N + i0;
        const uint8_t* growB = G + (jB >> 2) * N + i0;
        const int8x8_t shA = vdup_n_s8((int8_t)(-((int)((jA & 3) << 1))));
        const int8x8_t shB = vdup_n_s8((int8_t)(-((int)((jB & 3) << 1))));
        const float* pjA = Pf + (size_t)r * K;
        const float* pcjA = Pcf + (size_t)r * K;
        const float* pjB = pjA + K;
        const float* pcjB = pcjA + K;
        float* tsrA = ts + (size_t)r * ADM_FP_NI;
        float* tdrA = tdz + (size_t)r * ADM_FP_NI;
        float* tsrB = tsrA + ADM_FP_NI;
        float* tdrB = tdrA + ADM_FP_NI;
        for (int v = 0; v < n; v += 16) {
            float32x4_t hA0 = vdupq_n_f32(0.0f), hA1 = vdupq_n_f32(0.0f);
            float32x4_t hA2 = vdupq_n_f32(0.0f), hA3 = vdupq_n_f32(0.0f);
            float32x4_t omA0 = vdupq_n_f32(0.0f), omA1 = vdupq_n_f32(0.0f);
            float32x4_t omA2 = vdupq_n_f32(0.0f), omA3 = vdupq_n_f32(0.0f);
            float32x4_t hB0 = vdupq_n_f32(0.0f), hB1 = vdupq_n_f32(0.0f);
            float32x4_t hB2 = vdupq_n_f32(0.0f), hB3 = vdupq_n_f32(0.0f);
            float32x4_t omB0 = vdupq_n_f32(0.0f), omB1 = vdupq_n_f32(0.0f);
            float32x4_t omB2 = vdupq_n_f32(0.0f), omB3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * Np + i0 + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t q2 = vld1q_f32(qk + 8);
                const float32x4_t q3 = vld1q_f32(qk + 12);
                const float32x4_t pA = vdupq_n_f32(pjA[k]), pcA = vdupq_n_f32(pcjA[k]);
                const float32x4_t pB = vdupq_n_f32(pjB[k]), pcB = vdupq_n_f32(pcjB[k]);
                hA0 = vfmaq_f32(hA0, pA, q0); hA1 = vfmaq_f32(hA1, pA, q1);
                hA2 = vfmaq_f32(hA2, pA, q2); hA3 = vfmaq_f32(hA3, pA, q3);
                omA0 = vfmaq_f32(omA0, pcA, q0); omA1 = vfmaq_f32(omA1, pcA, q1);
                omA2 = vfmaq_f32(omA2, pcA, q2); omA3 = vfmaq_f32(omA3, pcA, q3);
                hB0 = vfmaq_f32(hB0, pB, q0); hB1 = vfmaq_f32(hB1, pB, q1);
                hB2 = vfmaq_f32(hB2, pB, q2); hB3 = vfmaq_f32(hB3, pB, q3);
                omB0 = vfmaq_f32(omB0, pcB, q0); omB1 = vfmaq_f32(omB1, pcB, q1);
                omB2 = vfmaq_f32(omB2, pcB, q2); omB3 = vfmaq_f32(omB3, pcB, q3);
            }
            uint32x4_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
            adm_load_g8_neon(growA + v,     avail0 - v,     shA, &uA0, &uA1);
            adm_load_g8_neon(growA + v + 8, avail0 - v - 8, shA, &uA2, &uA3);
            adm_load_g8_neon(growB + v,     avail0 - v,     shB, &uB0, &uB1);
            adm_load_g8_neon(growB + v + 8, avail0 - v - 8, shB, &uB2, &uB3);
            adm_fp_emit4(uA0, hA0, omA0, tsrA + v,      tdrA + v);
            adm_fp_emit4(uA1, hA1, omA1, tsrA + v + 4,  tdrA + v + 4);
            adm_fp_emit4(uA2, hA2, omA2, tsrA + v + 8,  tdrA + v + 8);
            adm_fp_emit4(uA3, hA3, omA3, tsrA + v + 12, tdrA + v + 12);
            adm_fp_emit4(uB0, hB0, omB0, tsrB + v,      tdrB + v);
            adm_fp_emit4(uB1, hB1, omB1, tsrB + v + 4,  tdrB + v + 4);
            adm_fp_emit4(uB2, hB2, omB2, tsrB + v + 8,  tdrB + v + 8);
            adm_fp_emit4(uB3, hB3, omB3, tsrB + v + 12, tdrB + v + 12);
        }
    }
    if (r < c) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const int8x8_t sh_neg = vdup_n_s8((int8_t)(-((int)((j & 3) << 1))));
        const float* pj = Pf + (size_t)r * K;
        const float* pcj = Pcf + (size_t)r * K;
        float* tsr = ts + (size_t)r * ADM_FP_NI;
        float* tdr = tdz + (size_t)r * ADM_FP_NI;
        for (int v = 0; v < n; v += 8) {
            float32x4_t h0 = vdupq_n_f32(0.0f), h1 = vdupq_n_f32(0.0f);
            float32x4_t om0 = vdupq_n_f32(0.0f), om1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * Np + i0 + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t pk = vdupq_n_f32(pj[k]);
                const float32x4_t pck = vdupq_n_f32(pcj[k]);
                h0 = vfmaq_f32(h0, pk, q0);
                h1 = vfmaq_f32(h1, pk, q1);
                om0 = vfmaq_f32(om0, pck, q0);
                om1 = vfmaq_f32(om1, pck, q1);
            }
            uint32x4_t u0, u1;
            adm_load_g8_neon(grow + v, avail0 - v, sh_neg, &u0, &u1);
            adm_fp_emit4(u0, h0, om0, tsr + v,     tdr + v);
            adm_fp_emit4(u1, h1, om1, tsr + v + 4, tdr + v + 4);
        }
    }
}

/* 4 x 6 dot-product microkernel exploiting ARM64's 32 NEON registers. */
ADM_FI void adm_mk_nt4(const int RS, const int RC, int n,
                       const float* __restrict X, int ldx,
                       const float* __restrict Y, size_t ldy,
                       double* __restrict out, int ldo)
{
    float32x4_t acc[4][6];
    for (int s = 0; s < RS; s++)
        for (int c = 0; c < RC; c++)
            acc[s][c] = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        const float32x4_t x0 = vld1q_f32(X + i);
        const float32x4_t x1 = (RS > 1) ? vld1q_f32(X + (size_t)ldx + i) : vdupq_n_f32(0.0f);
        const float32x4_t x2 = (RS > 2) ? vld1q_f32(X + 2 * (size_t)ldx + i) : vdupq_n_f32(0.0f);
        const float32x4_t x3 = (RS > 3) ? vld1q_f32(X + 3 * (size_t)ldx + i) : vdupq_n_f32(0.0f);
        for (int c = 0; c < RC; c++) {
            const float32x4_t y = vld1q_f32(Y + (size_t)c * ldy + i);
            acc[0][c] = vfmaq_f32(acc[0][c], x0, y);
            if (RS > 1) acc[1][c] = vfmaq_f32(acc[1][c], x1, y);
            if (RS > 2) acc[2][c] = vfmaq_f32(acc[2][c], x2, y);
            if (RS > 3) acc[3][c] = vfmaq_f32(acc[3][c], x3, y);
        }
    }
    for (int s = 0; s < RS; s++)
        for (int c = 0; c < RC; c++)
            out[(size_t)s * ldo + c] += (double)vaddvq_f32(acc[s][c]);
}

#define ADM_MKNT4_ROWS(RS, RC) \
    adm_mk_nt4(RS, RC, n, X + (size_t)s * ADM_FP_NI, ADM_FP_NI, Yr, ldy, out + (size_t)s * ldo + r, ldo)

static void adm_fp_stage2(int c, int rows, int n, const float* X, const float* Y, size_t ldy,
                          double* out, int ldo)
{
    for (int r = 0; r < rows; r += 6) {
        const int rc = (rows - r) < 6 ? (rows - r) : 6;
        const float* Yr = Y + (size_t)r * ldy;
        int s = 0;
        for (; s + 4 <= c; s += 4) {
            switch (rc) {
            case 6: ADM_MKNT4_ROWS(4, 6); break;
            case 5: ADM_MKNT4_ROWS(4, 5); break;
            case 4: ADM_MKNT4_ROWS(4, 4); break;
            case 3: ADM_MKNT4_ROWS(4, 3); break;
            case 2: ADM_MKNT4_ROWS(4, 2); break;
            default: ADM_MKNT4_ROWS(4, 1); break;
            }
        }
        switch (c - s) {
        case 3:
            switch (rc) {
            case 6: ADM_MKNT4_ROWS(3, 6); break;
            case 5: ADM_MKNT4_ROWS(3, 5); break;
            case 4: ADM_MKNT4_ROWS(3, 4); break;
            case 3: ADM_MKNT4_ROWS(3, 3); break;
            case 2: ADM_MKNT4_ROWS(3, 2); break;
            default: ADM_MKNT4_ROWS(3, 1); break;
            }
            break;
        case 2:
            switch (rc) {
            case 6: ADM_MKNT4_ROWS(2, 6); break;
            case 5: ADM_MKNT4_ROWS(2, 5); break;
            case 4: ADM_MKNT4_ROWS(2, 4); break;
            case 3: ADM_MKNT4_ROWS(2, 3); break;
            case 2: ADM_MKNT4_ROWS(2, 2); break;
            default: ADM_MKNT4_ROWS(2, 1); break;
            }
            break;
        case 1:
            switch (rc) {
            case 6: ADM_MKNT4_ROWS(1, 6); break;
            case 5: ADM_MKNT4_ROWS(1, 5); break;
            case 4: ADM_MKNT4_ROWS(1, 4); break;
            case 3: ADM_MKNT4_ROWS(1, 3); break;
            case 2: ADM_MKNT4_ROWS(1, 2); break;
            default: ADM_MKNT4_ROWS(1, 1); break;
            }
            break;
        default:
            break;
        }
    }
}

#undef ADM_MKNT4_ROWS

/* -------------------------------------------------------- log-likelihood */

/* Natural log of 2 positive normal doubles (fdlibm's e_log.c reduction and
 * minimax polynomial, < 1 ulp). */
ADM_FI float64x2_t adm_log2_pd(float64x2_t x)
{
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    const float64x2_t one = vdupq_n_f64(1.0), two = vdupq_n_f64(2.0), half = vdupq_n_f64(0.5);
    const uint64x2_t bits = vreinterpretq_u64_f64(x);
    const uint64x2_t e = vshrq_n_u64(bits, 52);
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
        vdupq_n_u64(0x3FF0000000000000ULL)));
    const uint64x2_t big = vcgtq_f64(m, vdupq_n_f64(1.4142135623730951));
    m = vbslq_f64(big, vmulq_f64(m, half), m);
    const int64x2_t ei = vsubq_s64(vreinterpretq_s64_u64(e), vreinterpretq_s64_u64(big));
    const float64x2_t k = vcvtq_f64_s64(vsubq_s64(ei, vdupq_n_s64(1023)));
    const float64x2_t f = vsubq_f64(m, one);
    const float64x2_t s = vdivq_f64(f, vaddq_f64(two, f));
    const float64x2_t z = vmulq_f64(s, s);
    const float64x2_t w = vmulq_f64(z, z);
    float64x2_t t1 = vfmaq_f64(vdupq_n_f64(2.222219843214978396e-01), w, vdupq_n_f64(1.531383769920937332e-01));
    t1 = vfmaq_f64(vdupq_n_f64(3.999999999940941908e-01), w, t1);
    t1 = vmulq_f64(w, t1);
    float64x2_t t2 = vfmaq_f64(vdupq_n_f64(1.818357216161805012e-01), w, vdupq_n_f64(1.479819860511658591e-01));
    t2 = vfmaq_f64(vdupq_n_f64(2.857142874366239149e-01), w, t2);
    t2 = vfmaq_f64(vdupq_n_f64(6.666666666666735130e-01), w, t2);
    t2 = vmulq_f64(z, t2);
    const float64x2_t R = vaddq_f64(t1, t2);
    const float64x2_t hfsq = vmulq_f64(half, vmulq_f64(f, f));
    /* k*ln2_hi - ((hfsq - (s*(hfsq+R) + k*ln2_lo)) - f) */
    const float64x2_t inner = vfmaq_f64(vmulq_f64(s, vaddq_f64(hfsq, R)),
                                        k, vdupq_n_f64(1.90821492927058770002e-10));
    return vfmaq_f64(vsubq_f64(f, vsubq_f64(hfsq, inner)),
                     k, vdupq_n_f64(6.93147180369123816490e-01));
}

#define ADM_FL_MUL_SNP(S, H0, H1, H2, H3)                                                          \
    do {                                                                                           \
        float64x2_t c0 = vmaxq_f64(vminq_f64(H0, hi), lo);                                         \
        float64x2_t c1 = vmaxq_f64(vminq_f64(H1, hi), lo);                                         \
        float64x2_t c2 = vmaxq_f64(vminq_f64(H2, hi), lo);                                         \
        float64x2_t c3 = vmaxq_f64(vminq_f64(H3, hi), lo);                                         \
        const float64x2_t o0 = vsubq_f64(one, c0), o1 = vsubq_f64(one, c1);                        \
        const float64x2_t o2 = vsubq_f64(one, c2), o3 = vsubq_f64(one, c3);                        \
        const uint64x2_t mx0 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(raw0, 62 - 2 * (S)))); \
        const uint64x2_t mx1 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(raw1, 62 - 2 * (S)))); \
        const uint64x2_t mx2 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(raw2, 62 - 2 * (S)))); \
        const uint64x2_t mx3 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(raw3, 62 - 2 * (S)))); \
        const uint64x2_t my0 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(ry0,  63 - 2 * (S)))); \
        const uint64x2_t my1 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(ry1,  63 - 2 * (S)))); \
        const uint64x2_t my2 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(ry2,  63 - 2 * (S)))); \
        const uint64x2_t my3 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(ry3,  63 - 2 * (S)))); \
        const uint64x2_t mm0 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(rm0,  63 - 2 * (S)))); \
        const uint64x2_t mm1 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(rm1,  63 - 2 * (S)))); \
        const uint64x2_t mm2 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(rm2,  63 - 2 * (S)))); \
        const uint64x2_t mm3 = vcltzq_s64(vreinterpretq_s64_u64(vshlq_n_u64(rm3,  63 - 2 * (S)))); \
        prod0 = vmulq_f64(prod0, vbslq_f64(mm0, one, vmulq_f64(vbslq_f64(mx0, c0, o0), vbslq_f64(my0, c0, o0)))); \
        prod1 = vmulq_f64(prod1, vbslq_f64(mm1, one, vmulq_f64(vbslq_f64(mx1, c1, o1), vbslq_f64(my1, c1, o1)))); \
        prod2 = vmulq_f64(prod2, vbslq_f64(mm2, one, vmulq_f64(vbslq_f64(mx2, c2, o2), vbslq_f64(my2, c2, o2)))); \
        prod3 = vmulq_f64(prod3, vbslq_f64(mm3, one, vmulq_f64(vbslq_f64(mx3, c3, o3), vbslq_f64(my3, c3, o3)))); \
    } while (0)

/* 4 SNPs x 8 individuals jammed into 16 independent float64x2_t FMA accumulators
 * so Q is loaded once per 4 SNPs and P once per 8 individuals without spilling
 * q[K] to the stack at large K. Np is always a multiple of 16. */
ADM_FI double adm_fl_kernel(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                            const double* __restrict P, size_t j0, int c,
                            const double* __restrict Qt4)
{
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t lo = vdupq_n_f64(1e-15), hi = vdupq_n_f64(1.0 - 1e-15);
    const int nrow = (c + 3) >> 2;
    const uint8_t* g0 = G + (j0 >> 2) * N;
    const double* P0 = P + j0 * K;
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0), acc3 = vdupq_n_f64(0.0);
    for (size_t i = 0; i < Np; i += 8) {
        const double* qbA = Qt4 + i * K;
        const double* qbB = Qt4 + (i + 4) * K;
        const ptrdiff_t availA = (ptrdiff_t)N - (ptrdiff_t)i;
        const ptrdiff_t availB = (ptrdiff_t)N - (ptrdiff_t)(i + 4);
        for (int rp = 0; rp < nrow; rp += 2) {
            float64x2_t prod0 = one, prod1 = one, prod2 = one, prod3 = one;
            const int rend = (rp + 2) < nrow ? (rp + 2) : nrow;
            for (int row = rp; row < rend; row++) {
                uint64x2_t raw0, raw1, raw2, raw3;
                adm_load_g4_neon(g0 + (size_t)row * N + i,     availA, &raw0, &raw1);
                adm_load_g4_neon(g0 + (size_t)row * N + i + 4, availB, &raw2, &raw3);
                const uint64x2_t r10 = vshrq_n_u64(raw0, 1), r11 = vshrq_n_u64(raw1, 1);
                const uint64x2_t r12 = vshrq_n_u64(raw2, 1), r13 = vshrq_n_u64(raw3, 1);
                const uint64x2_t ry0 = vorrq_u64(raw0, r10), ry1 = vorrq_u64(raw1, r11);
                const uint64x2_t ry2 = vorrq_u64(raw2, r12), ry3 = vorrq_u64(raw3, r13);
                const uint64x2_t rm0 = vandq_u64(raw0, r10), rm1 = vandq_u64(raw1, r11);
                const uint64x2_t rm2 = vandq_u64(raw2, r12), rm3 = vandq_u64(raw3, r13);
                const double* pr = P0 + (size_t)row * 4 * K;
                const int ns = c - 4 * row;
                if (ns >= 4) {
                    float64x2_t s00 = vdupq_n_f64(0.0), s01 = vdupq_n_f64(0.0), s02 = vdupq_n_f64(0.0), s03 = vdupq_n_f64(0.0);
                    float64x2_t s10 = vdupq_n_f64(0.0), s11 = vdupq_n_f64(0.0), s12 = vdupq_n_f64(0.0), s13 = vdupq_n_f64(0.0);
                    float64x2_t s20 = vdupq_n_f64(0.0), s21 = vdupq_n_f64(0.0), s22 = vdupq_n_f64(0.0), s23 = vdupq_n_f64(0.0);
                    float64x2_t s30 = vdupq_n_f64(0.0), s31 = vdupq_n_f64(0.0), s32 = vdupq_n_f64(0.0), s33 = vdupq_n_f64(0.0);
                    for (int k = 0; k < K; k++) {
                        const float64x2_t q0 = vld1q_f64(qbA + 4 * k);
                        const float64x2_t q1 = vld1q_f64(qbA + 4 * k + 2);
                        const float64x2_t q2 = vld1q_f64(qbB + 4 * k);
                        const float64x2_t q3 = vld1q_f64(qbB + 4 * k + 2);
                        const float64x2_t p0 = vdupq_n_f64(pr[k]);
                        const float64x2_t p1 = vdupq_n_f64(pr[K + k]);
                        const float64x2_t p2 = vdupq_n_f64(pr[2 * K + k]);
                        const float64x2_t p3 = vdupq_n_f64(pr[3 * K + k]);
                        s00 = vfmaq_f64(s00, p0, q0); s01 = vfmaq_f64(s01, p0, q1);
                        s02 = vfmaq_f64(s02, p0, q2); s03 = vfmaq_f64(s03, p0, q3);
                        s10 = vfmaq_f64(s10, p1, q0); s11 = vfmaq_f64(s11, p1, q1);
                        s12 = vfmaq_f64(s12, p1, q2); s13 = vfmaq_f64(s13, p1, q3);
                        s20 = vfmaq_f64(s20, p2, q0); s21 = vfmaq_f64(s21, p2, q1);
                        s22 = vfmaq_f64(s22, p2, q2); s23 = vfmaq_f64(s23, p2, q3);
                        s30 = vfmaq_f64(s30, p3, q0); s31 = vfmaq_f64(s31, p3, q1);
                        s32 = vfmaq_f64(s32, p3, q2); s33 = vfmaq_f64(s33, p3, q3);
                    }
                    ADM_FL_MUL_SNP(0, s00, s01, s02, s03);
                    ADM_FL_MUL_SNP(1, s10, s11, s12, s13);
                    ADM_FL_MUL_SNP(2, s20, s21, s22, s23);
                    ADM_FL_MUL_SNP(3, s30, s31, s32, s33);
                } else {
                    for (int s = 0; s < ns; s++) {
                        const double* ps = pr + (size_t)s * K;
                        float64x2_t h0 = vdupq_n_f64(0.0), h1 = vdupq_n_f64(0.0);
                        float64x2_t h2 = vdupq_n_f64(0.0), h3 = vdupq_n_f64(0.0);
                        for (int k = 0; k < K; k++) {
                            const float64x2_t pk = vdupq_n_f64(ps[k]);
                            h0 = vfmaq_f64(h0, pk, vld1q_f64(qbA + 4 * k));
                            h1 = vfmaq_f64(h1, pk, vld1q_f64(qbA + 4 * k + 2));
                            h2 = vfmaq_f64(h2, pk, vld1q_f64(qbB + 4 * k));
                            h3 = vfmaq_f64(h3, pk, vld1q_f64(qbB + 4 * k + 2));
                        }
                        if (s == 0) { ADM_FL_MUL_SNP(0, h0, h1, h2, h3); }
                        else if (s == 1) { ADM_FL_MUL_SNP(1, h0, h1, h2, h3); }
                        else { ADM_FL_MUL_SNP(2, h0, h1, h2, h3); }
                    }
                }
            }
            acc0 = vaddq_f64(acc0, adm_log2_pd(prod0));
            acc1 = vaddq_f64(acc1, adm_log2_pd(prod1));
            acc2 = vaddq_f64(acc2, adm_log2_pd(prod2));
            acc3 = vaddq_f64(acc3, adm_log2_pd(prod3));
        }
    }
    return vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3)));
}

#undef ADM_FL_MUL_SNP

static void adm_log_array(const double* x, double* y, size_t n)
{
    for (size_t i = 0; i + 4 <= n; i += 4) {
        vst1q_f64(y + i,     adm_log2_pd(vld1q_f64(x + i)));
        vst1q_f64(y + i + 2, adm_log2_pd(vld1q_f64(x + i + 2)));
    }
}

/* ---------------------------------------------------------------- EM pass */

ADM_FI void adm_fe_emit4(uint32x4_t u, float32x4_t h, float32x4_t om,
                         float* ar, float* br)
{
    const uint32x4_t three = vdupq_n_u32(3);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t lo = vdupq_n_f32(1e-10f);
    const uint32x4_t miss = vceqq_u32(u, three);
    const float32x4_t g = vcvtq_f32_u32(u);
    h = vmaxq_f32(h, lo);
    om = vmaxq_f32(om, lo);
    const float32x4_t rr = vdivq_f32(one, vmulq_f32(h, om));
    const float32x4_t ih = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(om, rr)), miss));
    const float32x4_t io = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(h, rr)), miss));
    vst1q_f32(ar, vmulq_f32(g, ih));
    vst1q_f32(br, vmulq_f32(vsubq_f32(two, g), io));
}

ADM_FI void adm_fe_stage1(const int K, const uint8_t* __restrict G, size_t N, size_t Np,
                          size_t j0, int c, size_t i0, int n,
                          const float* __restrict Pf, const float* __restrict Pcf,
                          const float* __restrict Qt, float* __restrict at, float* __restrict bt)
{
    const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
    int r = 0;
    for (; r + 2 <= c; r += 2) {
        const size_t jA = j0 + (size_t)r;
        const size_t jB = jA + 1;
        const uint8_t* growA = G + (jA >> 2) * N + i0;
        const uint8_t* growB = G + (jB >> 2) * N + i0;
        const int8x8_t shA = vdup_n_s8((int8_t)(-((int)((jA & 3) << 1))));
        const int8x8_t shB = vdup_n_s8((int8_t)(-((int)((jB & 3) << 1))));
        const float* pjA = Pf + (size_t)r * K;
        const float* pcjA = Pcf + (size_t)r * K;
        const float* pjB = pjA + K;
        const float* pcjB = pcjA + K;
        float* arA = at + (size_t)r * ADM_FE_NI;
        float* brA = bt + (size_t)r * ADM_FE_NI;
        float* arB = arA + ADM_FE_NI;
        float* brB = brA + ADM_FE_NI;
        for (int v = 0; v < n; v += 16) {
            float32x4_t hA0 = vdupq_n_f32(0.0f), hA1 = vdupq_n_f32(0.0f);
            float32x4_t hA2 = vdupq_n_f32(0.0f), hA3 = vdupq_n_f32(0.0f);
            float32x4_t omA0 = vdupq_n_f32(0.0f), omA1 = vdupq_n_f32(0.0f);
            float32x4_t omA2 = vdupq_n_f32(0.0f), omA3 = vdupq_n_f32(0.0f);
            float32x4_t hB0 = vdupq_n_f32(0.0f), hB1 = vdupq_n_f32(0.0f);
            float32x4_t hB2 = vdupq_n_f32(0.0f), hB3 = vdupq_n_f32(0.0f);
            float32x4_t omB0 = vdupq_n_f32(0.0f), omB1 = vdupq_n_f32(0.0f);
            float32x4_t omB2 = vdupq_n_f32(0.0f), omB3 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * Np + i0 + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t q2 = vld1q_f32(qk + 8);
                const float32x4_t q3 = vld1q_f32(qk + 12);
                const float32x4_t pA = vdupq_n_f32(pjA[k]), pcA = vdupq_n_f32(pcjA[k]);
                const float32x4_t pB = vdupq_n_f32(pjB[k]), pcB = vdupq_n_f32(pcjB[k]);
                hA0 = vfmaq_f32(hA0, pA, q0); hA1 = vfmaq_f32(hA1, pA, q1);
                hA2 = vfmaq_f32(hA2, pA, q2); hA3 = vfmaq_f32(hA3, pA, q3);
                omA0 = vfmaq_f32(omA0, pcA, q0); omA1 = vfmaq_f32(omA1, pcA, q1);
                omA2 = vfmaq_f32(omA2, pcA, q2); omA3 = vfmaq_f32(omA3, pcA, q3);
                hB0 = vfmaq_f32(hB0, pB, q0); hB1 = vfmaq_f32(hB1, pB, q1);
                hB2 = vfmaq_f32(hB2, pB, q2); hB3 = vfmaq_f32(hB3, pB, q3);
                omB0 = vfmaq_f32(omB0, pcB, q0); omB1 = vfmaq_f32(omB1, pcB, q1);
                omB2 = vfmaq_f32(omB2, pcB, q2); omB3 = vfmaq_f32(omB3, pcB, q3);
            }
            uint32x4_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
            adm_load_g8_neon(growA + v,     avail0 - v,     shA, &uA0, &uA1);
            adm_load_g8_neon(growA + v + 8, avail0 - v - 8, shA, &uA2, &uA3);
            adm_load_g8_neon(growB + v,     avail0 - v,     shB, &uB0, &uB1);
            adm_load_g8_neon(growB + v + 8, avail0 - v - 8, shB, &uB2, &uB3);
            adm_fe_emit4(uA0, hA0, omA0, arA + v,      brA + v);
            adm_fe_emit4(uA1, hA1, omA1, arA + v + 4,  brA + v + 4);
            adm_fe_emit4(uA2, hA2, omA2, arA + v + 8,  brA + v + 8);
            adm_fe_emit4(uA3, hA3, omA3, arA + v + 12, brA + v + 12);
            adm_fe_emit4(uB0, hB0, omB0, arB + v,      brB + v);
            adm_fe_emit4(uB1, hB1, omB1, arB + v + 4,  brB + v + 4);
            adm_fe_emit4(uB2, hB2, omB2, arB + v + 8,  brB + v + 8);
            adm_fe_emit4(uB3, hB3, omB3, arB + v + 12, brB + v + 12);
        }
    }
    if (r < c) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const int8x8_t sh_neg = vdup_n_s8((int8_t)(-((int)((j & 3) << 1))));
        const float* pj = Pf + (size_t)r * K;
        const float* pcj = Pcf + (size_t)r * K;
        float* ar = at + (size_t)r * ADM_FE_NI;
        float* br = bt + (size_t)r * ADM_FE_NI;
        for (int v = 0; v < n; v += 8) {
            float32x4_t h0 = vdupq_n_f32(0.0f), h1 = vdupq_n_f32(0.0f);
            float32x4_t om0 = vdupq_n_f32(0.0f), om1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k++) {
                const float* qk = Qt + (size_t)k * Np + i0 + v;
                const float32x4_t q0 = vld1q_f32(qk);
                const float32x4_t q1 = vld1q_f32(qk + 4);
                const float32x4_t pk = vdupq_n_f32(pj[k]);
                const float32x4_t pck = vdupq_n_f32(pcj[k]);
                h0 = vfmaq_f32(h0, pk, q0);
                h1 = vfmaq_f32(h1, pk, q1);
                om0 = vfmaq_f32(om0, pck, q0);
                om1 = vfmaq_f32(om1, pck, q1);
            }
            uint32x4_t u0, u1;
            adm_load_g8_neon(grow + v, avail0 - v, sh_neg, &u0, &u1);
            adm_fe_emit4(u0, h0, om0, ar + v,     br + v);
            adm_fe_emit4(u1, h1, om1, ar + v + 4, br + v + 4);
        }
    }
}

/* ------------------------------------------------------------ SVD passes */

ADM_FI void adm_fs_decode(const uint8_t* __restrict G, size_t N, size_t j0, int c,
                          size_t i0, int n, const float* __restrict f,
                          const float* __restrict w, float* __restrict X)
{
    const uint32x4_t three = vdupq_n_u32(3);
    const ptrdiff_t avail0 = (ptrdiff_t)N - (ptrdiff_t)i0;
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const int8x8_t sh_neg = vdup_n_s8((int8_t)(-((int)((j & 3) << 1))));
        const float32x4_t u = vdupq_n_f32(2.0f * f[j]);
        const float32x4_t s = vdupq_n_f32(w ? w[j] : 1.0f);
        float* xr = X + (size_t)r * ADM_FS_NI;
        for (int v = 0; v < n; v += 8) {
            uint32x4_t g0, g1;
            adm_load_g8_neon(grow + v, avail0 - v, sh_neg, &g0, &g1);
            const uint32x4_t miss0 = vceqq_u32(g0, three);
            const uint32x4_t miss1 = vceqq_u32(g1, three);
            const float32x4_t x0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(g0), u), s);
            const float32x4_t x1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(g1), u), s);
            vst1q_f32(xr + v,     vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x0), miss0)));
            vst1q_f32(xr + v + 4, vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x1), miss1)));
        }
    }
}

#endif /* ADM_FAST_AVX2 / ADM_FAST_NEON */

/* ------------------------------------------- shared tile & block drivers */

static void adm_fq_stage2(int rows, int c, const float* coef, int ldc,
                          const float* B, int nbp, double* out)
{
    for (int cb = 0; cb < nbp; cb += 16) {
        int r = 0;
        for (; r + 6 <= rows; r += 6)
            adm_mk_nn(6, c, coef + r, ldc, B + cb, nbp, out + (size_t)r * nbp + cb, nbp);
        const float* cr = coef + r;
        double* orow = out + (size_t)r * nbp + cb;
        switch (rows - r) {
        case 1: adm_mk_nn(1, c, cr, ldc, B + cb, nbp, orow, nbp); break;
        case 2: adm_mk_nn(2, c, cr, ldc, B + cb, nbp, orow, nbp); break;
        case 3: adm_mk_nn(3, c, cr, ldc, B + cb, nbp, orow, nbp); break;
        case 4: adm_mk_nn(4, c, cr, ldc, B + cb, nbp, orow, nbp); break;
        case 5: adm_mk_nn(5, c, cr, ldc, B + cb, nbp, orow, nbp); break;
        default: break;
        }
    }
}

#define ADM_FQ_STAGE1_CASE(KK) \
    case KK: adm_fq_stage1(KK, G, N, nrows, j0, c, ib, nb, nbp, rec, S, Qt, ts, tdz, wt, Cf, Z0f); break;

/* Gradient and Hessian of the Q subproblem for individuals [ib, ib + nb),
 * written as full K x K matrices (xtx, row-major per individual) and K-vectors
 * (xtz), in the same form as the original kernel:
 *
 *   xtx = sum_j ts P_j P_j^T - t2 (P_j 1^T + 1 P_j^T) + t2 1 1^T,
 *   xtz = sum_j tdz P_j + t2z 1.
 *
 * With 1 - h ~ 1e-5 the terms t2 ~ 1e10 cancel to O(1) in that expansion, which
 * float32 cannot resolve. The SQP step only depends on xtx / xtz in the
 * sum-zero subspace (the tableau adds mu 1 1^T and constrains sum(delta)), so
 * they are accumulated with SNP-centred coefficients Pc = P - mean_k(P):
 *
 *   xtx = sum_j ts Pc Pc^T + u 1^T + 1 u^T + c 1 1^T,  u = sum_j (ts pbar - t2) Pc,
 *         c = sum_j ts pbar^2 - 2 t2 pbar + t2,
 *   xtz = sum_j tdz Pc + (tdz pbar + t2z) 1.
 *
 * The sum-zero part (first terms) has no cancellation; rounding is confined to
 * u, c and the constant gradient shift, which do not change the step.
 *
 * coef: records from adm_fq_prepare for all M SNPs, or NULL to build them per
 * tile in the workspace. */
static void adm_fq_block(const uint8_t* G, size_t N, size_t M, int K,
                         const double* P, const float* coef, const double* Q, size_t ib, int nb,
                         double* xtx, double* xtz, void* ws)
{
    const int nbp = (int)adm_round_up((size_t)nb, 16);
    const int npair = K * (K + 1) / 2;
    const int S = adm_fq_coef_stride(K);
    const size_t nrows = (M + 3) / 4;
    float* Qt = (float*)adm_align64(ws);
    float* ts = (float*)adm_align64(Qt + (size_t)K * nbp);
    float* tdz = ts + (size_t)ADM_FQ_TILE * nbp;
    float* wt = tdz + (size_t)ADM_FQ_TILE * nbp;
    float* Cf = wt + (size_t)ADM_FQ_TILE * nbp;
    float* Z0f = Cf + nbp;
    float* rec_ws = (float*)adm_align64(Z0f + nbp);
    double* Hd = (double*)adm_align64(rec_ws + (size_t)ADM_FQ_TILE * S);
    double* Zd = Hd + (size_t)npair * nbp;
    double* Ud = Zd + (size_t)K * nbp;
    double* Cd = Ud + (size_t)K * nbp;
    double* Z0d = Cd + nbp;

    for (int k = 0; k < K; k++) {
        float* qk = Qt + (size_t)k * nbp;
        for (int li = 0; li < nb; li++)
            qk[li] = (float)Q[(ib + (size_t)li) * K + k];
        for (int li = nb; li < nbp; li++)
            qk[li] = 0.0f;
    }
    memset(Cf, 0, 2 * (size_t)nbp * sizeof(float));
    memset(Hd, 0, ((size_t)npair + 2 * (size_t)K + 2) * nbp * sizeof(double));

    for (size_t j0 = 0; j0 < M; j0 += ADM_FQ_TILE) {
        const int c = (int)((M - j0) < ADM_FQ_TILE ? (M - j0) : ADM_FQ_TILE);
        const float* rec;
        if (coef != NULL) {
            rec = coef + j0 * S;
        } else {
            adm_fq_prepare(P + j0 * K, K, 0, (size_t)c, rec_ws);
            rec = rec_ws;
        }
        switch (K) {
            ADM_FQ_STAGE1_CASE(1) ADM_FQ_STAGE1_CASE(2) ADM_FQ_STAGE1_CASE(3)
            ADM_FQ_STAGE1_CASE(4) ADM_FQ_STAGE1_CASE(5) ADM_FQ_STAGE1_CASE(6)
            ADM_FQ_STAGE1_CASE(7) ADM_FQ_STAGE1_CASE(8)
        default:
            adm_fq_stage1(K, G, N, nrows, j0, c, ib, nb, nbp, rec, S, Qt, ts, tdz, wt, Cf, Z0f);
            break;
        }
        adm_fq_stage2(npair, c, rec + 3 * K + 1, S, ts, nbp, Hd);
        adm_fq_stage2(K, c, rec + 2 * K, S, tdz, nbp, Zd);
        adm_fq_stage2(K, c, rec + 2 * K, S, wt, nbp, Ud);
        for (int li = 0; li < nbp; li++) {
            Cd[li] += (double)Cf[li];
            Z0d[li] += (double)Z0f[li];
        }
        memset(Cf, 0, 2 * (size_t)nbp * sizeof(float));
    }

    for (int li = 0; li < nb; li++) {
        double* X = xtx + (size_t)li * K * K;
        double* z = xtz + (size_t)li * K;
        int pr = 0;
        for (int k = 0; k < K; k++) {
            z[k] = Zd[(size_t)k * nbp + li] + Z0d[li];
            for (int k2 = k; k2 < K; k2++) {
                double v = Hd[(size_t)pr * nbp + li] + Ud[(size_t)k * nbp + li]
                         + Ud[(size_t)k2 * nbp + li] + Cd[li];
                X[k * K + k2] = v;
                X[k2 * K + k] = v;
                pr++;
            }
        }
    }
}

#define ADM_FP_STAGE1_CASE(KK) \
    case KK: adm_fp_stage1(KK, G, N, Np, j0, c, i0, n, Pf, Pcf, Qt, ts, tdz); break;

/* Hessian (packed upper triangle, npair per SNP) and gradient (K per SNP) of the
 * P subproblem for SNPs [j0, j0 + c), c <= ADM_FP_TILE. Hp and gp are zeroed here. */
static void adm_fp_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P,
                        size_t j0, int c, const float* Qt, const float* QPt,
                        double* Hp, double* gp, void* ws)
{
    const int npair = K * (K + 1) / 2;
    float* ts = (float*)adm_align64(ws);
    float* tdz = ts + (size_t)ADM_FP_TILE * ADM_FP_NI;
    float* Pf = tdz + (size_t)ADM_FP_TILE * ADM_FP_NI;
    float* Pcf = Pf + (size_t)ADM_FP_TILE * K;

    for (int r = 0; r < c; r++) {
        const double* pj = P + (j0 + (size_t)r) * K;
        for (int k = 0; k < K; k++) {
            Pf[(size_t)r * K + k] = (float)pj[k];
            Pcf[(size_t)r * K + k] = (float)(1.0 - pj[k]);
        }
    }
    memset(Hp, 0, (size_t)c * npair * sizeof(double));
    memset(gp, 0, (size_t)c * K * sizeof(double));

    for (size_t i0 = 0; i0 < Np; i0 += ADM_FP_NI) {
        const int n = (int)((Np - i0) < ADM_FP_NI ? (Np - i0) : ADM_FP_NI);
        switch (K) {
            ADM_FP_STAGE1_CASE(1) ADM_FP_STAGE1_CASE(2) ADM_FP_STAGE1_CASE(3)
            ADM_FP_STAGE1_CASE(4) ADM_FP_STAGE1_CASE(5) ADM_FP_STAGE1_CASE(6)
            ADM_FP_STAGE1_CASE(7) ADM_FP_STAGE1_CASE(8)
        default:
            adm_fp_stage1(K, G, N, Np, j0, c, i0, n, Pf, Pcf, Qt, ts, tdz);
            break;
        }
        adm_fp_stage2(c, npair, n, ts, QPt + i0, Np, Hp, npair);
        adm_fp_stage2(c, K, n, tdz, Qt + i0, Np, gp, K);
    }
}

#define ADM_FL_CASE(KK) \
    case KK: return adm_fl_kernel(KK, G, N, Np, P, j0, c, Qt4);

/* Log-likelihood of SNPs [j0, j0 + c), j0 a multiple of 4 (K <= ADM_FL_KMAX). */
static double adm_fl_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P,
                          size_t j0, int c, const double* Qt4, void* ws)
{
    (void)ws;
    switch (K) {
        ADM_FL_CASE(1) ADM_FL_CASE(2) ADM_FL_CASE(3) ADM_FL_CASE(4)
        ADM_FL_CASE(5) ADM_FL_CASE(6) ADM_FL_CASE(7) ADM_FL_CASE(8)
    default:
        return adm_fl_kernel(K, G, N, Np, P, j0, c, Qt4);
    }
}

/* out[r][0:width] += sum_j coef[j][r] B[j][0:width] (width a multiple of 16). */
static void adm_nn_acc(int rows, int c, const float* coef, int ldc,
                       const float* B, int ldb, int width, double* out, int ldo)
{
    for (int cb = 0; cb < width; cb += 16) {
        int r = 0;
        for (; r + 6 <= rows; r += 6)
            adm_mk_nn(6, c, coef + r, ldc, B + cb, ldb, out + (size_t)r * ldo + cb, ldo);
        const float* cr = coef + r;
        double* orow = out + (size_t)r * ldo + cb;
        switch (rows - r) {
        case 1: adm_mk_nn(1, c, cr, ldc, B + cb, ldb, orow, ldo); break;
        case 2: adm_mk_nn(2, c, cr, ldc, B + cb, ldb, orow, ldo); break;
        case 3: adm_mk_nn(3, c, cr, ldc, B + cb, ldb, orow, ldo); break;
        case 4: adm_mk_nn(4, c, cr, ldc, B + cb, ldb, orow, ldo); break;
        case 5: adm_mk_nn(5, c, cr, ldc, B + cb, ldb, orow, ldo); break;
        default: break;
        }
    }
}

#define ADM_FE_STAGE1_CASE(KK) \
    case KK: adm_fe_stage1(KK, G, N, Np, j0, c, i0, n, Pf, Pcf, Qt, at, bt); break;

/* EM statistics of SNPs [j0, j0 + c), c <= ADM_FE_TILE:
 *   A[r][k] = sum_i a q_ik,  B[r][k] = sum_i b q_ik   (zeroed here),
 *   T[k][i] += sum_r a P_rk + b (1 - P_rk)             (per-thread, row length Np).
 * All terms are >= 0, so the float accumulation within a tile has no cancellation;
 * the original kernel's d = a - b form is recovered as A - B. */
static void adm_fe_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P,
                        size_t j0, int c, const float* Qt,
                        double* A, double* B, double* T, void* ws)
{
    float* at = (float*)adm_align64(ws);
    float* bt = at + (size_t)ADM_FE_TILE * ADM_FE_NI;
    float* Pf = bt + (size_t)ADM_FE_TILE * ADM_FE_NI;
    float* Pcf = Pf + (size_t)ADM_FE_TILE * K;
    for (int r = 0; r < c; r++) {
        const double* pj = P + (j0 + (size_t)r) * K;
        for (int k = 0; k < K; k++) {
            Pf[(size_t)r * K + k] = (float)pj[k];
            Pcf[(size_t)r * K + k] = (float)(1.0 - pj[k]);
        }
    }
    memset(A, 0, (size_t)c * K * sizeof(double));
    memset(B, 0, (size_t)c * K * sizeof(double));
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FE_NI) {
        const int n = (int)((Np - i0) < ADM_FE_NI ? (Np - i0) : ADM_FE_NI);
        switch (K) {
            ADM_FE_STAGE1_CASE(1) ADM_FE_STAGE1_CASE(2) ADM_FE_STAGE1_CASE(3)
            ADM_FE_STAGE1_CASE(4) ADM_FE_STAGE1_CASE(5) ADM_FE_STAGE1_CASE(6)
            ADM_FE_STAGE1_CASE(7) ADM_FE_STAGE1_CASE(8)
        default:
            adm_fe_stage1(K, G, N, Np, j0, c, i0, n, Pf, Pcf, Qt, at, bt);
            break;
        }
        adm_fp_stage2(c, K, n, at, Qt + i0, Np, A, K);
        adm_fp_stage2(c, K, n, bt, Qt + i0, Np, B, K);
        adm_nn_acc(K, c, Pf, K, at, ADM_FE_NI, n, T + i0, (int)Np);
        adm_nn_acc(K, c, Pcf, K, bt, ADM_FE_NI, n, T + i0, (int)Np);
    }
}

/* out[j][k] = sum_i X[j][i] O[i][k] for SNPs [j0, j0 + c), c <= ADM_FS_TILE
 * (out row length kp, float). */
static void adm_fs_xo_tile(const uint8_t* G, size_t N, size_t Np, int kp,
                           const float* f, const float* w, size_t j0, int c,
                           const float* Ot, float* out, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* pd = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    memset(pd, 0, (size_t)c * kp * sizeof(double));
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode(G, N, j0, c, i0, n, f, w, X);
        adm_fp_stage2(c, kp, n, X, Ot + i0, Np, pd, kp);
    }
    for (int r = 0; r < c; r++)
        for (int k = 0; k < kp; k++)
            out[(j0 + (size_t)r) * kp + k] = (float)pd[(size_t)r * kp + k];
}

/* out[i][k] = sum_j X[j][i] Pin[j][k] over all M SNPs for individuals
 * [i0, i0 + nb), nb <= ADM_FS_NI a multiple of 16 (out row length kp, float). */
static void adm_fs_xtp_block(const uint8_t* G, size_t N, size_t M, int kp,
                             const float* f, const float* w, const float* Pin,
                             size_t i0, int nb, float* out, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* T = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    memset(T, 0, (size_t)kp * nb * sizeof(double));
    for (size_t j0 = 0; j0 < M; j0 += ADM_FS_TILE) {
        const int c = (int)((M - j0) < ADM_FS_TILE ? (M - j0) : ADM_FS_TILE);
        adm_fs_decode(G, N, j0, c, i0, nb, f, w, X);
        adm_nn_acc(kp, c, Pin + j0 * kp, kp, X, ADM_FS_NI, nb, T, nb);
    }
    for (int v = 0; v < nb && i0 + (size_t)v < N; v++)
        for (int k = 0; k < kp; k++)
            out[(i0 + (size_t)v) * kp + k] = (float)T[(size_t)k * nb + v];
}

/* Fused single-pass power-iteration tile: H += X_tile^T (X_tile O), where H is
 * per-thread (kp x Np) float64. For Np <= ADM_FS_NI, G is decoded once per tile;
 * for larger Np, the c-SNP slice of G stays hot in cache across the two inner loops. */
static void adm_fs_xtx_tile(const uint8_t* G, size_t N, size_t Np, int kp,
                            const float* f, const float* w, size_t j0, int c,
                            const float* Ot, double* H, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* pd = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    float* A = (float*)adm_align64(pd + (size_t)ADM_FS_TILE * kp);
    memset(pd, 0, (size_t)c * kp * sizeof(double));
    if (Np <= ADM_FS_NI) {
        const int n = (int)Np;
        adm_fs_decode(G, N, j0, c, 0, n, f, w, X);
        adm_fp_stage2(c, kp, n, X, Ot, Np, pd, kp);
        for (int r = 0; r < c * kp; r++) A[r] = (float)pd[r];
        adm_nn_acc(kp, c, A, kp, X, ADM_FS_NI, n, H, (int)Np);
        return;
    }
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode(G, N, j0, c, i0, n, f, w, X);
        adm_fp_stage2(c, kp, n, X, Ot + i0, Np, pd, kp);
    }
    for (int r = 0; r < c * kp; r++) A[r] = (float)pd[r];
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode(G, N, j0, c, i0, n, f, w, X);
        adm_nn_acc(kp, c, A, kp, X, ADM_FS_NI, n, H + i0, (int)Np);
    }
}

#else /* !ADM_FAST: stubs, never called (adm_fast_available() == 0). */

static inline int adm_fq_coef_stride(int K) { return 3 * K + 1 + K * (K + 1) / 2; }
static void adm_fq_prepare(const double* P, int K, size_t j0, size_t j1, float* coef)
{ (void)P; (void)K; (void)j0; (void)j1; (void)coef; }
static void adm_fq_block(const uint8_t* G, size_t N, size_t M, int K, const double* P,
                         const float* coef, const double* Q, size_t ib, int nb,
                         double* xtx, double* xtz, void* ws)
{ (void)G; (void)N; (void)M; (void)K; (void)P; (void)coef; (void)Q; (void)ib; (void)nb; (void)xtx; (void)xtz; (void)ws; }
static void adm_fp_prepare(const double* Q, size_t N, size_t Np, int K, size_t i0, size_t i1,
                           float* Qt, float* QPt)
{ (void)Q; (void)N; (void)Np; (void)K; (void)i0; (void)i1; (void)Qt; (void)QPt; }
static void adm_fp_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P, size_t j0,
                        int c, const float* Qt, const float* QPt, double* Hp, double* gp, void* ws)
{ (void)G; (void)N; (void)Np; (void)K; (void)P; (void)j0; (void)c; (void)Qt; (void)QPt; (void)Hp; (void)gp; (void)ws; }
static void adm_fl_prepare(const double* Q, size_t N, size_t Np, int K, size_t i0, size_t i1, double* Qt)
{ (void)Q; (void)N; (void)Np; (void)K; (void)i0; (void)i1; (void)Qt; }
static double adm_fl_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P, size_t j0,
                          int c, const double* Qt, void* ws)
{ (void)G; (void)N; (void)Np; (void)K; (void)P; (void)j0; (void)c; (void)Qt; (void)ws; return 0.0; }
static void adm_log_array(const double* x, double* y, size_t n)
{ (void)x; (void)y; (void)n; }
static void adm_fe_prepare(const double* Q, size_t N, size_t Np, int K, size_t i0, size_t i1, float* Qt)
{ (void)Q; (void)N; (void)Np; (void)K; (void)i0; (void)i1; (void)Qt; }
static void adm_fe_tile(const uint8_t* G, size_t N, size_t Np, int K, const double* P, size_t j0,
                        int c, const float* Qt, double* A, double* B, double* T, void* ws)
{ (void)G; (void)N; (void)Np; (void)K; (void)P; (void)j0; (void)c; (void)Qt; (void)A; (void)B; (void)T; (void)ws; }
/* Portable tiled SVD passes (used on non-AVX2 / ARM CPUs so SVD never
 * materialises (chunk x N) float buffers on any architecture). */
static void adm_fs_decode_scalar(const uint8_t* __restrict G, size_t N, size_t j0, int c,
                                 size_t i0, int n, const float* __restrict f,
                                 const float* __restrict w, float* __restrict X)
{
    const int n_valid = (i0 < N) ? (int)((N - i0) < (size_t)n ? (N - i0) : (size_t)n) : 0;
    for (int r = 0; r < c; r++) {
        const size_t j = j0 + (size_t)r;
        const uint8_t* grow = G + (j >> 2) * N + i0;
        const int sh = (int)((j & 3) << 1);
        const float u = 2.0f * f[j];
        const float s = w ? w[j] : 1.0f;
        float* xr = X + (size_t)r * ADM_FS_NI;
        for (int v = 0; v < n_valid; v++) {
            const uint32_t g = (uint32_t)((grow[v] >> sh) & 3u);
            xr[v] = (g == 3u) ? 0.0f : ((float)g - u) * s;
        }
        for (int v = n_valid; v < n; v++) xr[v] = 0.0f;
    }
}

static void adm_fs_xo_tile(const uint8_t* G, size_t N, size_t Np, int kp, const float* f,
                           const float* w, size_t j0, int c, const float* Ot, float* out, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* pd = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    memset(pd, 0, (size_t)c * kp * sizeof(double));
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode_scalar(G, N, j0, c, i0, n, f, w, X);
        for (int r = 0; r < c; r++) {
            const float* xr = X + (size_t)r * ADM_FS_NI;
            double* pr = pd + (size_t)r * kp;
            for (int k = 0; k < kp; k++) {
                const float* ok = Ot + (size_t)k * Np + i0;
                float s = 0.0f;
                for (int v = 0; v < n; v++) s += xr[v] * ok[v];
                pr[k] += (double)s;
            }
        }
    }
    for (int r = 0; r < c; r++)
        for (int k = 0; k < kp; k++)
            out[(j0 + (size_t)r) * kp + k] = (float)pd[(size_t)r * kp + k];
}

static void adm_fs_xtp_block(const uint8_t* G, size_t N, size_t M, int kp, const float* f,
                             const float* w, const float* Pin, size_t i0, int nb, float* out, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* T = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    float acc0[ADM_FS_NI], acc1[ADM_FS_NI], acc2[ADM_FS_NI], acc3[ADM_FS_NI];
    memset(T, 0, (size_t)kp * nb * sizeof(double));
    for (size_t j0 = 0; j0 < M; j0 += ADM_FS_TILE) {
        const int c = (int)((M - j0) < ADM_FS_TILE ? (M - j0) : ADM_FS_TILE);
        adm_fs_decode_scalar(G, N, j0, c, i0, nb, f, w, X);
        int k = 0;
        for (; k + 4 <= kp; k += 4) {
            memset(acc0, 0, (size_t)nb * sizeof(float));
            memset(acc1, 0, (size_t)nb * sizeof(float));
            memset(acc2, 0, (size_t)nb * sizeof(float));
            memset(acc3, 0, (size_t)nb * sizeof(float));
            for (int r = 0; r < c; r++) {
                const float* pr = Pin + (j0 + (size_t)r) * kp + k;
                const float p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
                const float* xr = X + (size_t)r * ADM_FS_NI;
                for (int v = 0; v < nb; v++) {
                    const float xv = xr[v];
                    acc0[v] += p0 * xv;
                    acc1[v] += p1 * xv;
                    acc2[v] += p2 * xv;
                    acc3[v] += p3 * xv;
                }
            }
            double* t0 = T + (size_t)(k + 0) * nb;
            double* t1 = T + (size_t)(k + 1) * nb;
            double* t2 = T + (size_t)(k + 2) * nb;
            double* t3 = T + (size_t)(k + 3) * nb;
            for (int v = 0; v < nb; v++) {
                t0[v] += (double)acc0[v];
                t1[v] += (double)acc1[v];
                t2[v] += (double)acc2[v];
                t3[v] += (double)acc3[v];
            }
        }
        for (; k < kp; k++) {
            memset(acc0, 0, (size_t)nb * sizeof(float));
            for (int r = 0; r < c; r++) {
                const float p0 = Pin[(j0 + (size_t)r) * kp + k];
                const float* xr = X + (size_t)r * ADM_FS_NI;
                for (int v = 0; v < nb; v++) acc0[v] += p0 * xr[v];
            }
            double* t0 = T + (size_t)k * nb;
            for (int v = 0; v < nb; v++) t0[v] += (double)acc0[v];
        }
    }
    for (int v = 0; v < nb && i0 + (size_t)v < N; v++)
        for (int k = 0; k < kp; k++)
            out[(i0 + (size_t)v) * kp + k] = (float)T[(size_t)k * nb + v];
}

static void adm_fs_xtx_tile(const uint8_t* G, size_t N, size_t Np, int kp,
                            const float* f, const float* w, size_t j0, int c,
                            const float* Ot, double* H, void* ws)
{
    float* X = (float*)adm_align64(ws);
    double* pd = (double*)adm_align64(X + (size_t)ADM_FS_TILE * ADM_FS_NI);
    float* A = (float*)adm_align64(pd + (size_t)ADM_FS_TILE * kp);
    float acc0[ADM_FS_NI], acc1[ADM_FS_NI], acc2[ADM_FS_NI], acc3[ADM_FS_NI];
    memset(pd, 0, (size_t)c * kp * sizeof(double));
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode_scalar(G, N, j0, c, i0, n, f, w, X);
        for (int r = 0; r < c; r++) {
            const float* xr = X + (size_t)r * ADM_FS_NI;
            double* pr = pd + (size_t)r * kp;
            for (int k = 0; k < kp; k++) {
                const float* ok = Ot + (size_t)k * Np + i0;
                float s = 0.0f;
                for (int v = 0; v < n; v++) s += xr[v] * ok[v];
                pr[k] += (double)s;
            }
        }
        if (Np <= ADM_FS_NI) {
            for (int r = 0; r < c * kp; r++) A[r] = (float)pd[r];
            int k = 0;
            for (; k + 4 <= kp; k += 4) {
                memset(acc0, 0, (size_t)n * sizeof(float));
                memset(acc1, 0, (size_t)n * sizeof(float));
                memset(acc2, 0, (size_t)n * sizeof(float));
                memset(acc3, 0, (size_t)n * sizeof(float));
                for (int r = 0; r < c; r++) {
                    const float* ar = A + (size_t)r * kp + k;
                    const float a0 = ar[0], a1 = ar[1], a2 = ar[2], a3 = ar[3];
                    const float* xr = X + (size_t)r * ADM_FS_NI;
                    for (int v = 0; v < n; v++) {
                        const float xv = xr[v];
                        acc0[v] += a0 * xv;
                        acc1[v] += a1 * xv;
                        acc2[v] += a2 * xv;
                        acc3[v] += a3 * xv;
                    }
                }
                double* h0 = H + (size_t)(k + 0) * Np;
                double* h1 = H + (size_t)(k + 1) * Np;
                double* h2 = H + (size_t)(k + 2) * Np;
                double* h3 = H + (size_t)(k + 3) * Np;
                for (int v = 0; v < n; v++) {
                    h0[v] += (double)acc0[v];
                    h1[v] += (double)acc1[v];
                    h2[v] += (double)acc2[v];
                    h3[v] += (double)acc3[v];
                }
            }
            for (; k < kp; k++) {
                memset(acc0, 0, (size_t)n * sizeof(float));
                for (int r = 0; r < c; r++) {
                    const float a0 = A[(size_t)r * kp + k];
                    const float* xr = X + (size_t)r * ADM_FS_NI;
                    for (int v = 0; v < n; v++) acc0[v] += a0 * xr[v];
                }
                double* h0 = H + (size_t)k * Np;
                for (int v = 0; v < n; v++) h0[v] += (double)acc0[v];
            }
            return;
        }
    }
    for (int r = 0; r < c * kp; r++) A[r] = (float)pd[r];
    for (size_t i0 = 0; i0 < Np; i0 += ADM_FS_NI) {
        const int n = (int)((Np - i0) < ADM_FS_NI ? (Np - i0) : ADM_FS_NI);
        adm_fs_decode_scalar(G, N, j0, c, i0, n, f, w, X);
        int k = 0;
        for (; k + 4 <= kp; k += 4) {
            memset(acc0, 0, (size_t)n * sizeof(float));
            memset(acc1, 0, (size_t)n * sizeof(float));
            memset(acc2, 0, (size_t)n * sizeof(float));
            memset(acc3, 0, (size_t)n * sizeof(float));
            for (int r = 0; r < c; r++) {
                const float* ar = A + (size_t)r * kp + k;
                const float a0 = ar[0], a1 = ar[1], a2 = ar[2], a3 = ar[3];
                const float* xr = X + (size_t)r * ADM_FS_NI;
                for (int v = 0; v < n; v++) {
                    const float xv = xr[v];
                    acc0[v] += a0 * xv;
                    acc1[v] += a1 * xv;
                    acc2[v] += a2 * xv;
                    acc3[v] += a3 * xv;
                }
            }
            double* h0 = H + (size_t)(k + 0) * Np + i0;
            double* h1 = H + (size_t)(k + 1) * Np + i0;
            double* h2 = H + (size_t)(k + 2) * Np + i0;
            double* h3 = H + (size_t)(k + 3) * Np + i0;
            for (int v = 0; v < n; v++) {
                h0[v] += (double)acc0[v];
                h1[v] += (double)acc1[v];
                h2[v] += (double)acc2[v];
                h3[v] += (double)acc3[v];
            }
        }
        for (; k < kp; k++) {
            memset(acc0, 0, (size_t)n * sizeof(float));
            for (int r = 0; r < c; r++) {
                const float a0 = A[(size_t)r * kp + k];
                const float* xr = X + (size_t)r * ADM_FS_NI;
                for (int v = 0; v < n; v++) acc0[v] += a0 * xr[v];
            }
            double* h0 = H + (size_t)k * Np + i0;
            for (int v = 0; v < n; v++) h0[v] += (double)acc0[v];
        }
    }
}

#endif /* ADM_FAST */

#endif /* ADM_FAST_CPU_H */
