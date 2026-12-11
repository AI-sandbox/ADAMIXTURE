#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

#define MAX_K 64
#define BPP_MAX_ITER 50
#define SINGULAR_TOL 1e-12
#define PIVOT_TOL 1e-8

// Gaussian elimination with partial pivoting on the Free subset.
template<int KMAX>
__device__ bool solve_subset(
    const double* __restrict__ A, const double* b, double* x,
    const int* F, int K, double* aug, int* map_idx)
{
    int n = 0;
    for (int i = 0; i < K; i++) {
        if (F[i] == 1) {
            map_idx[n] = i;
            n++;
        }
    }
    if (n == 0) return true;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            aug[i * (n + 1) + j] = A[map_idx[i] * K + map_idx[j]];
        aug[i * (n + 1) + n] = b[map_idx[i]];
    }

    for (int i = 0; i < n; i++) {
        int max_row = i;
        double max_val = aug[i * (n + 1) + i];
        if (max_val < 0.0) max_val = -max_val;

        for (int k = i + 1; k < n; k++) {
            double tmp = aug[k * (n + 1) + i];
            if (tmp < 0.0) tmp = -tmp;
            if (tmp > max_val) {
                max_val = tmp;
                max_row = k;
            }
        }

        if (max_val < SINGULAR_TOL) return false;

        if (max_row != i) {
            for (int j = i; j <= n; j++) {
                double tmp = aug[i * (n + 1) + j];
                aug[i * (n + 1) + j] = aug[max_row * (n + 1) + j];
                aug[max_row * (n + 1) + j] = tmp;
            }
        }

        double pivot = aug[i * (n + 1) + i];
        for (int j = i; j <= n; j++)
            aug[i * (n + 1) + j] /= pivot;

        for (int k = 0; k < n; k++) {
            if (k != i) {
                double tmp = aug[k * (n + 1) + i];
                for (int j = i; j <= n; j++)
                    aug[k * (n + 1) + j] -= tmp * aug[i * (n + 1) + j];
            }
        }
    }

    for (int i = 0; i < n; i++)
        x[map_idx[i]] = aug[i * (n + 1) + n];
    return true;
}

// Inverse of the K x K matrix A by Gauss-Jordan elimination with partial pivoting,
// in one block (W = K x 2K work array [A | I] in global memory, L2 resident). Replaces
// at::linalg_inv_ex, which launches several kernels per call; like it, no singularity
// check (A is a Gram matrix of clamped, normalised factors and is positive definite).
__global__ void gj_inverse_kernel(const double* __restrict__ A, double* __restrict__ W,
                                  double* __restrict__ Ainv, int K)
{
    const int K2 = 2 * K;
    __shared__ int piv;
    __shared__ double fac[MAX_K];
    for (int e = threadIdx.x; e < K * K2; e += blockDim.x) {
        const int r = e / K2, c = e % K2;
        W[e] = (c < K) ? A[r * K + c] : (c - K == r ? 1.0 : 0.0);
    }
    __syncthreads();
    for (int i = 0; i < K; i++) {
        if (threadIdx.x == 0) {
            int best = i;
            double bv = fabs(W[i * K2 + i]);
            for (int r = i + 1; r < K; r++) {
                const double v = fabs(W[r * K2 + i]);
                if (v > bv) { bv = v; best = r; }
            }
            piv = best;
        }
        __syncthreads();
        const int p = piv;
        if (p != i) {
            for (int c = threadIdx.x; c < K2; c += blockDim.x) {
                const double tmp = W[i * K2 + c];
                W[i * K2 + c] = W[p * K2 + c];
                W[p * K2 + c] = tmp;
            }
            __syncthreads();
        }
        const double piv_val = W[i * K2 + i];
        const double inv_p = (fabs(piv_val) > SINGULAR_TOL) ? (1.0 / piv_val) : 0.0;
        __syncthreads();
        for (int c = threadIdx.x; c < K2; c += blockDim.x) W[i * K2 + c] *= inv_p;
        if (inv_p == 0.0) {
            __syncthreads();
            continue;
        }
        // Snapshot the elimination factors W[r][i] before any thread overwrites them.
        for (int r = threadIdx.x; r < K; r += blockDim.x) fac[r] = W[r * K2 + i];
        __syncthreads();
        for (int e = threadIdx.x; e < K * K2; e += blockDim.x) {
            const int r = e / K2, c = e % K2;
            if (r != i) W[e] -= fac[r] * W[i * K2 + c];
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < K * K; e += blockDim.x) {
        const int r = e / K, c = e % K;
        Ainv[e] = W[r * K2 + K + c];
    }
}

// One thread per row: exact BVLS via Block Principal Pivoting, starting from the
// unconstrained solution x0 = A^{-1} b.
template<int KMAX>
__global__ void bvls_bpp_kernel(
    const double* __restrict__ A,     // K x K (shared across all rows)
    const double* __restrict__ Ainv,  // K x K inverse of A
    const double* __restrict__ B,     // M x K
    double* __restrict__ X,           // M x K (output)
    int M, int K,
    double lower, double upper)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const double* b = B + row * K;
    double* x = X + row * K;

    double aug[KMAX * (KMAX + 1)];
    int    map_idx[KMAX];
    int    F[KMAX];
    int    U[KMAX];
    double y[KMAX];
    double b_subset[KMAX];

    bool changed = false;
    for (int i = 0; i < K; i++) {
        double x0 = 0.0;
        for (int j = 0; j < K; j++) x0 += Ainv[i * K + j] * b[j];
        F[i] = 1;
        U[i] = 0;
        x[i] = x0;
        if (x[i] < lower - PIVOT_TOL) {
            F[i] = 0;
            U[i] = 0;
            changed = true;
        } else if (x[i] > upper + PIVOT_TOL) {
            F[i] = 0;
            U[i] = 1;
            changed = true;
        }
    }
    if (!changed) return;

    for (int iter = 1; iter < BPP_MAX_ITER; iter++) {
        for (int i = 0; i < K; i++) {
            if (F[i] == 1) {
                b_subset[i] = b[i];
                for (int j = 0; j < K; j++) {
                    if (F[j] == 0) {
                        if (U[j] == 1)
                            b_subset[i] -= A[i * K + j] * upper;
                        else
                            b_subset[i] -= A[i * K + j] * lower;
                    }
                }
            }
        }

        if (!solve_subset<KMAX>(A, b_subset, x, F, K, aug, map_idx))
            break;

        for (int i = 0; i < K; i++) {
            if (F[i] == 0) {
                x[i] = (U[i] == 1) ? upper : lower;
            }
        }

        for (int i = 0; i < K; i++) {
            y[i] = -b[i];
            for (int j = 0; j < K; j++)
                y[i] += A[i * K + j] * x[j];
        }

        changed = false;
        for (int i = 0; i < K; i++) {
            if (F[i] == 1) {
                if (x[i] < lower - PIVOT_TOL) {
                    F[i] = 0; U[i] = 0; changed = true;
                } else if (x[i] > upper + PIVOT_TOL) {
                    F[i] = 0; U[i] = 1; changed = true;
                }
            } else {
                if (U[i] == 0 && y[i] < -PIVOT_TOL) {
                    F[i] = 1; U[i] = 0; changed = true;
                } else if (U[i] == 1 && y[i] > PIVOT_TOL) {
                    F[i] = 1; U[i] = 0; changed = true;
                }
            }
        }

        if (!changed) break;
    }
}

// Warp-cooperative exact BVLS via Block Principal Pivoting with in-shared-memory
// Cholesky factorisation (A is symmetric positive definite). One warp (32 lanes)
// collaborates on each row, eliminating both the O(K^2) per-thread local-memory
// spills and intra-warp divergence across active sets.
template<int KM, int WPB>
__global__ void __launch_bounds__(WPB * 32)
bvls_bpp_warp_kernel(
    const double* __restrict__ A,     // K x K (SPD, shared across all rows)
    const double* __restrict__ Ainv,  // K x K inverse of A
    const double* __restrict__ B,     // M x K
    double* __restrict__ X,           // M x K (output)
    int M, int K,
    double lower, double upper)
{
    constexpr int LT = (KM * (KM + 1)) / 2;
    __shared__ double sL_all[WPB][LT];
    __shared__ double sb_all[WPB][KM];
    __shared__ double sx_all[WPB][KM];
    __shared__ double srhs_all[WPB][KM];
    __shared__ int smap_all[WPB][KM];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    double* sL = sL_all[warp];
    double* sb = sb_all[warp];
    double* sx = sx_all[warp];
    double* srhs = srhs_all[warp];
    int* smap = smap_all[warp];

    const uint64_t full_mask = (K == 64) ? ~0ULL : ((1ULL << K) - 1ULL);
    const int64_t stride = (int64_t)gridDim.x * WPB;

    for (int64_t row = (int64_t)blockIdx.x * WPB + warp; row < M; row += stride) {
        const double* b = B + row * K;
        double* x_out = X + row * K;

        // Load b into shared memory.
        for (int i = lane; i < K; i += 32) sb[i] = b[i];
        __syncwarp();

        // Unconstrained solution x0 = A^{-1} b and initial active set (F_mask, U_mask).
        bool f0 = false, u0 = false, f1 = false, u1 = false;
        bool chg = false;
        if (lane < K) {
            double x0 = 0.0;
            const double* ainv_r = Ainv + lane * K;
            for (int j = 0; j < K; ++j) x0 += __ldg(&ainv_r[j]) * sb[j];
            sx[lane] = x0;
            if (x0 < lower - PIVOT_TOL) {
                f0 = false; u0 = false; chg = true;
            } else if (x0 > upper + PIVOT_TOL) {
                f0 = false; u0 = true; chg = true;
            } else {
                f0 = true; u0 = false;
            }
        }
        if constexpr (KM > 32) {
            const int i1 = lane + 32;
            if (i1 < K) {
                double x0 = 0.0;
                const double* ainv_r = Ainv + i1 * K;
                for (int j = 0; j < K; ++j) x0 += __ldg(&ainv_r[j]) * sb[j];
                sx[i1] = x0;
                if (x0 < lower - PIVOT_TOL) {
                    f1 = false; u1 = false; chg = true;
                } else if (x0 > upper + PIVOT_TOL) {
                    f1 = false; u1 = true; chg = true;
                } else {
                    f1 = true; u1 = false;
                }
            }
        }
        __syncwarp();

        if (!__any_sync(0xffffffffu, chg)) {
            for (int i = lane; i < K; i += 32) x_out[i] = sx[i];
            __syncwarp();
            continue;
        }

        uint64_t F_mask = (uint64_t)__ballot_sync(0xffffffffu, f0);
        uint64_t U_mask = (uint64_t)__ballot_sync(0xffffffffu, u0);
        if constexpr (KM > 32) {
            F_mask |= ((uint64_t)__ballot_sync(0xffffffffu, f1) << 32);
            U_mask |= ((uint64_t)__ballot_sync(0xffffffffu, u1) << 32);
        }

        for (int iter = 1; iter < BPP_MAX_ITER; ++iter) {
            const int n = __popcll(F_mask);

            if (n > 0) {
                // Compact free indices into smap[0..n-1] via hardware popcount.
                for (int i = lane; i < K; i += 32) {
                    if ((F_mask >> i) & 1ULL) {
                        const int pos = __popcll(F_mask & ((1ULL << i) - 1ULL));
                        smap[pos] = i;
                    }
                }
                __syncwarp();

                // Build reduced RHS: b_F - A_{F,B} x_B.
                const uint64_t B_mask = (~F_mask) & full_mask;
                for (int p = lane; p < n; p += 32) {
                    const int i = smap[p];
                    const double* a_row = A + i * K;
                    double val = sb[i];
                    uint64_t bm = B_mask;
                    while (bm) {
                        const int j = __ffsll(bm) - 1;
                        bm &= bm - 1ULL;
                        const double bv = ((U_mask >> j) & 1ULL) ? upper : lower;
                        val -= __ldg(&a_row[j]) * bv;
                    }
                    srhs[p] = val;
                }

                // Populate packed lower triangle of A_{F,F} in shared memory.
                const int n_lt = (n * (n + 1)) >> 1;
                const int cols_init = (n & 1) ? n : (n + 1);
                const bool odd_init = (n & 1) != 0;
                for (int idx = lane; idx < n_lt; idx += 32) {
                    const int a = idx / cols_init;
                    const int b_col = idx - a * cols_init;
                    int r, c;
                    if (odd_init) {
                        if (b_col < a) { r = a - 1; c = b_col; }
                        else           { r = n - 1 - a; c = b_col - a; }
                    } else {
                        if (b_col <= a) { r = a; c = b_col; }
                        else            { r = n - 1 - a; c = b_col - a - 1; }
                    }
                    sL[((r * (r + 1)) >> 1) + c] = __ldg(&A[smap[r] * K + smap[c]]);
                }
                __syncwarp();

                // In-place right-looking Cholesky: stores 1 / L_jj on the diagonal.
                bool ok = true;
                for (int j = 0; j < n; ++j) {
                    const int j_diag = ((j * (j + 1)) >> 1) + j;
                    const double diag = sL[j_diag];
                    if (diag <= SINGULAR_TOL) {
                        ok = false;
                        break;
                    }
                    const double inv_l = 1.0 / sqrt(diag);
                    if (lane == 0) sL[j_diag] = inv_l;
                    for (int r = j + 1 + lane; r < n; r += 32) {
                        sL[((r * (r + 1)) >> 1) + j] *= inv_l;
                    }
                    __syncwarp();

                    const int m = n - 1 - j;
                    if (m > 0) {
                        const int T = (m * (m + 1)) >> 1;
                        const int cols = (m & 1) ? m : (m + 1);
                        const bool odd = (m & 1) != 0;
                        for (int idx = lane; idx < T; idx += 32) {
                            const int a = idx / cols;
                            const int b_col = idx - a * cols;
                            int dr, dc;
                            if (odd) {
                                if (b_col < a) { dr = a - 1; dc = b_col; }
                                else           { dr = m - 1 - a; dc = b_col - a; }
                            } else {
                                if (b_col <= a) { dr = a; dc = b_col; }
                                else            { dr = m - 1 - a; dc = b_col - a - 1; }
                            }
                            const int r = j + 1 + dr;
                            const int c = j + 1 + dc;
                            const int r_off = (r * (r + 1)) >> 1;
                            const int c_off = (c * (c + 1)) >> 1;
                            sL[r_off + c] -= sL[r_off + j] * sL[c_off + j];
                        }
                        __syncwarp();
                    }
                }
                if (!ok) break;

                // Forward substitution: L z = rhs.
                for (int i = 0; i < n; ++i) {
                    const double zi = srhs[i] * sL[((i * (i + 1)) >> 1) + i];
                    if (lane == 0) srhs[i] = zi;
                    for (int r = i + 1 + lane; r < n; r += 32) {
                        srhs[r] -= sL[((r * (r + 1)) >> 1) + i] * zi;
                    }
                    __syncwarp();
                }

                // Backward substitution: L^T x_F = z.
                for (int i = n - 1; i >= 0; --i) {
                    const int i_off = (i * (i + 1)) >> 1;
                    const double xi = srhs[i] * sL[i_off + i];
                    if (lane == 0) srhs[i] = xi;
                    for (int c = lane; c < i; c += 32) {
                        srhs[c] -= sL[i_off + c] * xi;
                    }
                    __syncwarp();
                }

                for (int p = lane; p < n; p += 32) sx[smap[p]] = srhs[p];
            }

            // Clamp bound variables in sx.
            for (int i = lane; i < K; i += 32) {
                if (!((F_mask >> i) & 1ULL)) {
                    sx[i] = ((U_mask >> i) & 1ULL) ? upper : lower;
                }
            }
            __syncwarp();

            // Gradient y = A x - b and KKT check / active-set update.
            f0 = false; u0 = false; f1 = false; u1 = false;
            chg = false;
            if (lane < K) {
                const double* a_row = A + lane * K;
                double yi = -sb[lane];
                for (int j = 0; j < K; ++j) yi += __ldg(&a_row[j]) * sx[j];
                const bool is_f = ((F_mask >> lane) & 1ULL) != 0;
                const bool is_u = ((U_mask >> lane) & 1ULL) != 0;
                f0 = is_f; u0 = is_u;
                if (is_f) {
                    if (sx[lane] < lower - PIVOT_TOL) {
                        f0 = false; u0 = false; chg = true;
                    } else if (sx[lane] > upper + PIVOT_TOL) {
                        f0 = false; u0 = true; chg = true;
                    }
                } else {
                    if (!is_u && yi < -PIVOT_TOL) {
                        f0 = true; u0 = false; chg = true;
                    } else if (is_u && yi > PIVOT_TOL) {
                        f0 = true; u0 = false; chg = true;
                    }
                }
            }
            if constexpr (KM > 32) {
                const int i1 = lane + 32;
                if (i1 < K) {
                    const double* a_row = A + i1 * K;
                    double yi = -sb[i1];
                    for (int j = 0; j < K; ++j) yi += __ldg(&a_row[j]) * sx[j];
                    const bool is_f = ((F_mask >> i1) & 1ULL) != 0;
                    const bool is_u = ((U_mask >> i1) & 1ULL) != 0;
                    f1 = is_f; u1 = is_u;
                    if (is_f) {
                        if (sx[i1] < lower - PIVOT_TOL) {
                            f1 = false; u1 = false; chg = true;
                        } else if (sx[i1] > upper + PIVOT_TOL) {
                            f1 = false; u1 = true; chg = true;
                        }
                    } else {
                        if (!is_u && yi < -PIVOT_TOL) {
                            f1 = true; u1 = false; chg = true;
                        } else if (is_u && yi > PIVOT_TOL) {
                            f1 = true; u1 = false; chg = true;
                        }
                    }
                }
            }
            if (!__any_sync(0xffffffffu, chg)) break;
            F_mask = (uint64_t)__ballot_sync(0xffffffffu, f0);
            U_mask = (uint64_t)__ballot_sync(0xffffffffu, u0);
            if constexpr (KM > 32) {
                F_mask |= ((uint64_t)__ballot_sync(0xffffffffu, f1) << 32);
                U_mask |= ((uint64_t)__ballot_sync(0xffffffffu, u1) << 32);
            }
        }

        for (int i = lane; i < K; i += 32) x_out[i] = sx[i];
        __syncwarp();
    }
}

static inline bool bvls_use_warp(int K) {
    const char* v = std::getenv("ADAMIXTURE_BVLS_WARP");
    if (v && v[0] == '0') return false;
    if (v && v[0] == '1') return true;
    return K > 8;
}

static inline unsigned bvls_warp_blocks(int M, int wpb, const torch::Tensor& t) {
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, t.get_device());
    if (sms <= 0) sms = 32;
    const int64_t need = ((int64_t)M + wpb - 1) / wpb;
    return (unsigned)std::max<int64_t>(1, std::min<int64_t>(need, (int64_t)sms * 64));
}

template<int KM, int WPB>
void launch_bvls_bpp_warp_kernel(
    const torch::Tensor& A,
    const torch::Tensor& Ainv,
    const torch::Tensor& B,
    torch::Tensor& X,
    int M, int K,
    double lower, double upper)
{
    const unsigned blocks = bvls_warp_blocks(M, WPB, B);
    bvls_bpp_warp_kernel<KM, WPB><<<blocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<double>(),
        Ainv.data_ptr<double>(),
        B.data_ptr<double>(),
        X.data_ptr<double>(),
        M, K, lower, upper
    );
}

template<int KMAX>
void launch_bvls_bpp_kernel(
    const torch::Tensor& A,
    const torch::Tensor& Ainv,
    const torch::Tensor& B,
    torch::Tensor& X,
    int M, int K,
    double lower, double upper)
{
    int threads = 256;
    int blocks = (M + threads - 1) / threads;

    bvls_bpp_kernel<KMAX><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<double>(),
        Ainv.data_ptr<double>(),
        B.data_ptr<double>(),
        X.data_ptr<double>(),
        M, K, lower, upper
    );
}

// Host wrapper
torch::Tensor batch_bvls_bpp_cuda(
    const torch::Tensor& A,     // K x K
    const torch::Tensor& B,     // M x K
    double lower, double upper)
{
    int M = B.size(0);
    int K = B.size(1);

    TORCH_CHECK(K <= MAX_K, "K=", K, " exceeds MAX_K=", MAX_K);
    TORCH_CHECK(A.size(0) == K && A.size(1) == K, "A must be K x K");

    TORCH_CHECK(A.scalar_type() == torch::kFloat64 && B.scalar_type() == torch::kFloat64,
                "A and B must be float64");
    const torch::Tensor Ac = A.contiguous();
    const torch::Tensor Bc = B.contiguous();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(B.device());
    // A^{-1} in one small kernel (no host sync), and x0 = A^{-1} b per row inside the
    // BVLS kernel: at::linalg_inv_ex plus a float64 cuBLAS (M x K) @ (K x K) product cost
    // ~0.4 ms per call at M = 1e5 on a consumer GPU, ~4x the BVLS kernel itself.
    torch::Tensor W = torch::empty({K, 2 * K}, opts);
    torch::Tensor A_inv = torch::empty({K, K}, opts);
    gj_inverse_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        Ac.data_ptr<double>(), W.data_ptr<double>(), A_inv.data_ptr<double>(), K);
    torch::Tensor X = torch::empty({M, K}, opts);

    if (bvls_use_warp(K)) {
        if (K <= 16)
            launch_bvls_bpp_warp_kernel<16, 8>(Ac, A_inv, Bc, X, M, K, lower, upper);
        else if (K <= 32)
            launch_bvls_bpp_warp_kernel<32, 4>(Ac, A_inv, Bc, X, M, K, lower, upper);
        else if (K <= 48)
            launch_bvls_bpp_warp_kernel<48, 2>(Ac, A_inv, Bc, X, M, K, lower, upper);
        else
            launch_bvls_bpp_warp_kernel<64, 2>(Ac, A_inv, Bc, X, M, K, lower, upper);
    } else if (K <= 8)
        launch_bvls_bpp_kernel<8>(Ac, A_inv, Bc, X, M, K, lower, upper);
    else if (K <= 16)
        launch_bvls_bpp_kernel<16>(Ac, A_inv, Bc, X, M, K, lower, upper);
    else if (K <= 32)
        launch_bvls_bpp_kernel<32>(Ac, A_inv, Bc, X, M, K, lower, upper);
    else if (K <= 48)
        launch_bvls_bpp_kernel<48>(Ac, A_inv, Bc, X, M, K, lower, upper);
    else if (K <= 56)
        launch_bvls_bpp_kernel<56>(Ac, A_inv, Bc, X, M, K, lower, upper);
    else
        launch_bvls_bpp_kernel<64>(Ac, A_inv, Bc, X, M, K, lower, upper);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return X;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_bvls_bpp_cuda", &batch_bvls_bpp_cuda, "Batch BVLS via Block Principal Pivoting (CUDA)");
}

TORCH_LIBRARY(bvls_kernel, m) {
    m.def("batch_bvls_bpp_cuda(Tensor A, Tensor B, float lower, float upper) -> Tensor");
}

TORCH_LIBRARY_IMPL(bvls_kernel, CUDA, m) {
    m.impl("batch_bvls_bpp_cuda", TORCH_FN(batch_bvls_bpp_cuda));
}
