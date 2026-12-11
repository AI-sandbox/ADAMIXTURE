#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdlib>
#include <algorithm>
#include <c10/cuda/CUDAStream.h>

__device__ void sweep(double* matrix_a, int sz, int k, double* tmp, bool inverse) {
    double piv = matrix_a[k * sz + k];
    if (piv == 0.0) return;
    double p = 1.0 / piv;
    for (int i = 0; i < k; ++i) {
        tmp[i] = matrix_a[i * sz + k];
        matrix_a[i * sz + k] = 0.0;
    }
    tmp[k] = inverse ? 1.0 : -1.0;
    matrix_a[k * sz + k] = 0.0;
    for (int j = k + 1; j < sz; ++j) {
        tmp[j] = matrix_a[k * sz + j];
        matrix_a[k * sz + j] = 0.0;
    }
    for (int i = 0; i < sz; ++i) {
        double pv = p * tmp[i];
        double* row = matrix_a + i * sz;
        for (int j = i; j < sz; ++j) {
            row[j] -= pv * tmp[j];
        }
    }
}

__device__ int quadratic_program_device(
    double* delta, double* tableau, const double* par,
    int p, int c,
    double* d, double* tmp, int* swept)
{
    int sz = p + c + 1;
    double small = 1e-5;
    double tol = 1e-8;
    
    for (int i = 0; i < p; i++) {
        delta[i] = 0.0;
    }
    
    for (int i = 0; i < sz; i++) {
        d[i] = tableau[i * sz + i];
    }
    
    for (int i = 0; i < p; i++) {
        if (d[i] <= 0.0 || tableau[i * sz + i] < d[i] * tol) {
            return 0;
        } else {
            sweep(tableau, sz, i, tmp, false);
        }
    }
    
    for (int i = 0; i < p; i++) {
        swept[i] = 1;
    }
    
    for (int i = p; i < p + c; i++) {
        if (tableau[i * sz + i] >= 0.0) {
            return 0;
        } else {
            sweep(tableau, sz, i, tmp, false);
        }
    }
    
    for (int iteration = 1; iteration <= 1001; iteration++) {
        double a = 1.0;
        for (int i = 0; i < p; i++) {
            if (swept[i]) {
                double ui = tableau[i * sz + (sz - 1)];
                double ai;
                if (ui > 0.0) {
                    ai = 1.0 - par[i] - delta[i];
                } else {
                    ai = 0.0 - par[i] - delta[i];
                }
                if (fabs(ui) > 1e-10) {
                    double temp = ai / ui;
                    if (temp < a) {
                        a = temp;
                    }
                }
            }
        }
        
        for (int i = 0; i < p; i++) {
            if (swept[i]) {
                double ui = tableau[i * sz + (sz - 1)];
                delta[i] += a * ui;
                tableau[i * sz + (sz - 1)] = (1.0 - a) * ui;
                tableau[(sz - 1) * sz + i] = tableau[i * sz + (sz - 1)];
            }
        }
        
        bool cycle_main_loop = false;
        for (int i = 0; i < p; i++) {
            bool critical = (0.0 >= par[i] + delta[i] - small) || (1.0 <= par[i] + delta[i] + small);
            if (swept[i] && (fabs(tableau[i * sz + i]) > 1e-10) && critical) {
                sweep(tableau, sz, i, tmp, true);
                swept[i] = 0;
                cycle_main_loop = true;
                break;
            }
        }
        
        if (cycle_main_loop) continue;
        
        for (int i = 0; i < p; i++) {
            double ui = tableau[i * sz + (sz - 1)];
            bool violation = (ui > 0.0 && 0.0 >= par[i] + delta[i] - small) || (ui < 0.0 && 1.0 <= par[i] + delta[i] + small);
            if (!swept[i] && violation) {
                sweep(tableau, sz, i, tmp, false);
                swept[i] = 1;
                cycle_main_loop = true;
                break;
            }
        }
        
        if (cycle_main_loop) continue;
        
        return iteration;
    }
    return 0;
}

template <int KM>
__device__ void project_q_simplex_row(double* b, int n, double pseudocount) {
    double tau = 1.0 - n * pseudocount;
    double tsum = 0.0;
    double tmax = 0.0;
    bool bget = false;
    int idx[KM];
    
    for (int i = 0; i < n; i++) {
        b[i] -= pseudocount;
        idx[i] = i;
    }
    
    for (int i = 1; i < n; i++) {
        int key_idx = idx[i];
        double key_val = b[key_idx];
        int j = i - 1;
        while (j >= 0 && b[idx[j]] < key_val) {
            idx[j + 1] = idx[j];
            j = j - 1;
        }
        idx[j + 1] = key_idx;
    }
    
    for (int i = 0; i < n - 1; i++) {
        tsum += b[idx[i]];
        tmax = (tsum - tau) / (i + 1);
        if (tmax >= b[idx[i + 1]]) {
            bget = true;
            break;
        }
    }
    
    if (!bget) {
        tmax = (tsum + b[idx[n - 1]] - tau) / n;
    }
    
    for (int i = 0; i < n; i++) {
        double val = b[i] - tmax;
        if (val < 0.0) val = 0.0;
        b[i] = val + pseudocount;
    }
}

__device__ void project_p_box_row(double* b, int n, double pseudocount) {
    for (int i = 0; i < n; i++) {
        double val = b[i];
        if (val < pseudocount) val = pseudocount;
        if (val > 1.0 - pseudocount) val = 1.0 - pseudocount;
        b[i] = val;
    }
}

template <int KM>
__device__ void create_tableau_simplex_device(
    double* tableau, const double* matrix_q, const double* r,
    const double* x, const double* v_kk, int K)
{
    int sz = K + 2;
    double tmp_k[KM];
    double tmp_k2[KM];
    
    for (int i = 0; i < sz * sz; i++) {
        tableau[i] = 0.0;
    }
    
    for (int i = 0; i < K; i++) {
        tmp_k[i] = 0.0;
        for (int j = 0; j < K; j++) {
            tmp_k[i] += matrix_q[i * K + j] * v_kk[j * K + 0];
        }
    }
    
    for (int i = 0; i < K; i++) {
        tmp_k2[i] = 0.0;
        for (int j = 0; j < K; j++) {
            tmp_k2[i] += v_kk[i * K + j] * tmp_k[j];
        }
    }
    
    double norm1 = 0.0;
    for (int i = 0; i < K; i++) {
        norm1 += fabs(tmp_k2[i]);
    }
    
    double mu = (norm1 - 2.0 * fabs(tmp_k2[0])) / K;
    mu = 2.0 * mu;
    if (mu < 0.0) {
        mu = 0.0;
    }
    
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) {
            tableau[i * sz + j] = matrix_q[i * K + j] + mu;
        }
    }
    
    for (int i = 0; i < K; i++) {
        tableau[i * sz + K] = 1.0;
        tableau[K * sz + i] = 1.0;
        tableau[i * sz + (K + 1)] = -r[i];
        tableau[(K + 1) * sz + i] = -r[i];
    }
    
    tableau[K * sz + K] = 0.0;
    
    double sum_x = 0.0;
    for (int i = 0; i < K; i++) {
        sum_x += x[i];
    }
    
    tableau[K * sz + (K + 1)] = 1.0 - sum_x;
    tableau[(K + 1) * sz + K] = 1.0 - sum_x;
    tableau[(K + 1) * sz + (K + 1)] = 0.0;
}

__device__ void create_tableau_box_device(
    double* tableau, const double* matrix_q, const double* r,
    const double* x, int K)
{
    int sz = K + 1;
    for (int i = 0; i < sz * sz; i++) {
        tableau[i] = 0.0;
    }
    
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) {
            tableau[i * sz + j] = matrix_q[i * K + j];
        }
    }
    
    for (int i = 0; i < K; i++) {
        tableau[i * sz + K] = -r[i];
        tableau[K * sz + i] = -r[i];
    }
    
    tableau[K * sz + K] = 0.0;
}

template <int KM>
__global__ void sqp_solve_q_kernel(
    const double* __restrict__ XtX_q,
    const double* __restrict__ Xtz_q,
    const double* __restrict__ Q,
    double* __restrict__ Q_next,
    const double* __restrict__ v_kk,
    int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    
    // Per-thread scratch sized by the K bucket (local memory is reserved for every
    // resident thread, so a fixed 102 x 102 tableau costs GBs of VRAM).
    double tableau[(KM + 2) * (KM + 2)];
    double d_buf[KM + 2];
    double tmp_buf[KM + 2];
    int swept[KM];
    double delta[KM];
    
    create_tableau_simplex_device<KM>(tableau, XtX_q + i * K * K, Xtz_q + i * K, Q + i * K, v_kk, K);
    quadratic_program_device(delta, tableau, Q + i * K, K, 1, d_buf, tmp_buf, swept);
    
    for (int k = 0; k < K; k++) {
        Q_next[i * K + k] = Q[i * K + k] + delta[k];
    }
    project_q_simplex_row<KM>(Q_next + i * K, K, 1e-5);
}

template <int KM>
__global__ void sqp_solve_p_kernel(
    const double* __restrict__ XtX_p,
    const double* __restrict__ Xtz_p,
    const double* __restrict__ P,
    double* __restrict__ P_next,
    int M, int K)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= M) return;
    
    // Per-thread scratch sized by the K bucket (local memory is reserved for every
    // resident thread, so a fixed 102 x 102 tableau costs GBs of VRAM).
    double tableau[(KM + 2) * (KM + 2)];
    double d_buf[KM + 2];
    double tmp_buf[KM + 2];
    int swept[KM];
    double delta[KM];
    
    create_tableau_box_device(tableau, XtX_p + j * K * K, Xtz_p + j * K, P + j * K, K);
    quadratic_program_device(delta, tableau, P + j * K, K, 0, d_buf, tmp_buf, swept);
    
    for (int k = 0; k < K; k++) {
        P_next[j * K + k] = P[j * K + k] + delta[k];
    }
    project_p_box_row(P_next + j * K, K, 1e-5);
}

// --------------------------------------------------------------------------------
// Warp-per-problem variants (8 < K <= 32). The per-thread kernels above keep a
// (K+2)^2 FP64 tableau in local memory and re-stream it on every sweep, which
// makes them bound by local-memory traffic. Here one warp solves one problem with
// the tableau in shared memory: each lane updates one tableau row per sweep (the
// per-element FP64 operations are the same as in sweep()), and the scalar
// active-set logic is evaluated identically by every lane on shared values, so
// all branches are warp-uniform.
// --------------------------------------------------------------------------------
__device__ __forceinline__ void sweep_warp(double* T, int sz, int k, double* tmp,
                                           bool inverse, int lane) {
    __syncwarp();
    const double piv = T[k * sz + k];
    if (piv == 0.0) return;
    const double pinv = 1.0 / piv;
    for (int i = lane; i < sz; i += 32) {
        tmp[i] = (i < k) ? T[i * sz + k] : T[k * sz + i];
    }
    __syncwarp();
    for (int i = lane; i < sz; i += 32) {
        if (i < k) T[i * sz + k] = 0.0;
        else T[k * sz + i] = 0.0;
    }
    if (lane == 0) tmp[k] = inverse ? 1.0 : -1.0;
    __syncwarp();
    for (int i = lane; i < sz; i += 32) {
        const double pv = pinv * tmp[i];
        double* row = T + i * sz;
        for (int j = i; j < sz; ++j) row[j] -= pv * tmp[j];
    }
    __syncwarp();
}

// Same algorithm as quadratic_program_device; all pointers are this warp's smem.
__device__ void quadratic_program_warp(double* delta, double* T, const double* par,
                                       int p, int c, double* d, double* tmp, int* swept,
                                       int lane) {
    const int sz = p + c + 1;
    const double small = 1e-5;
    const double tol = 1e-8;

    for (int i = lane; i < p; i += 32) delta[i] = 0.0;
    for (int i = lane; i < sz; i += 32) d[i] = T[i * sz + i];
    __syncwarp();

    for (int i = 0; i < p; i++) {
        if (d[i] <= 0.0 || T[i * sz + i] < d[i] * tol) return;
        sweep_warp(T, sz, i, tmp, false, lane);
    }
    for (int i = lane; i < p; i += 32) swept[i] = 1;
    __syncwarp();
    for (int i = p; i < p + c; i++) {
        if (T[i * sz + i] >= 0.0) return;
        sweep_warp(T, sz, i, tmp, false, lane);
    }

    for (int iteration = 1; iteration <= 1001; iteration++) {
        double a = 1.0;
        for (int i = 0; i < p; i++) {
            if (swept[i]) {
                const double ui = T[i * sz + (sz - 1)];
                const double ai = (ui > 0.0) ? (1.0 - par[i] - delta[i]) : (0.0 - par[i] - delta[i]);
                if (fabs(ui) > 1e-10) {
                    const double temp = ai / ui;
                    if (temp < a) a = temp;
                }
            }
        }
        __syncwarp();
        for (int i = lane; i < p; i += 32) {
            if (swept[i]) {
                const double ui = T[i * sz + (sz - 1)];
                delta[i] += a * ui;
                T[i * sz + (sz - 1)] = (1.0 - a) * ui;
                T[(sz - 1) * sz + i] = T[i * sz + (sz - 1)];
            }
        }
        __syncwarp();

        int pick = -1;
        for (int i = 0; i < p; i++) {
            const bool critical = (0.0 >= par[i] + delta[i] - small) || (1.0 <= par[i] + delta[i] + small);
            if (swept[i] && (fabs(T[i * sz + i]) > 1e-10) && critical) { pick = i; break; }
        }
        if (pick >= 0) {
            sweep_warp(T, sz, pick, tmp, true, lane);
            if (lane == 0) swept[pick] = 0;
            __syncwarp();
            continue;
        }
        for (int i = 0; i < p; i++) {
            const double ui = T[i * sz + (sz - 1)];
            const bool violation = (ui > 0.0 && 0.0 >= par[i] + delta[i] - small) ||
                                   (ui < 0.0 && 1.0 <= par[i] + delta[i] + small);
            if (!swept[i] && violation) { pick = i; break; }
        }
        if (pick >= 0) {
            sweep_warp(T, sz, pick, tmp, false, lane);
            if (lane == 0) swept[pick] = 1;
            __syncwarp();
            continue;
        }
        return;
    }
}

template <int KM, int WPB>
__global__ void __launch_bounds__(WPB * 32)
sqp_solve_q_warp_kernel(const double* __restrict__ XtX_q, const double* __restrict__ Xtz_q,
                        const double* __restrict__ Q, double* __restrict__ Q_next,
                        const double* __restrict__ v_kk, int N, int K)
{
    constexpr int SZ = KM + 2;
    __shared__ double sT[WPB][SZ * SZ];
    __shared__ double sTmp[WPB][SZ];
    __shared__ double sD[WPB][SZ];
    __shared__ double sDelta[WPB][KM];
    __shared__ double sPar[WPB][KM];
    __shared__ double sAux[WPB][2 * KM];
    __shared__ int sSwept[WPB][KM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    double* T = sT[warp];
    const int sz = K + 2;

    for (int64_t prob = (int64_t)blockIdx.x * WPB + warp; prob < N; prob += (int64_t)gridDim.x * WPB) {
        const double* mq = XtX_q + prob * K * K;
        const double* r = Xtz_q + prob * K;
        const double* x = Q + prob * K;
        for (int i = lane; i < K; i += 32) {
            sPar[warp][i] = x[i];
            double t = 0.0;
            for (int j = 0; j < K; j++) t += mq[i * K + j] * v_kk[j * K + 0];
            sAux[warp][i] = t;
        }
        __syncwarp();
        for (int i = lane; i < K; i += 32) {
            double t = 0.0;
            for (int j = 0; j < K; j++) t += v_kk[i * K + j] * sAux[warp][j];
            sAux[warp][KM + i] = t;
        }
        __syncwarp();
        double norm1 = 0.0, sum_x = 0.0;
        for (int i = 0; i < K; i++) {
            norm1 += fabs(sAux[warp][KM + i]);
            sum_x += sPar[warp][i];
        }
        double mu = 2.0 * ((norm1 - 2.0 * fabs(sAux[warp][KM + 0])) / K);
        if (mu < 0.0) mu = 0.0;
        for (int idx = lane; idx < sz * sz; idx += 32) {
            const int i = idx / sz, j = idx % sz;
            double v = 0.0;
            if (i < K && j < K) v = mq[i * K + j] + mu;
            else if (i < K && j == K) v = 1.0;
            else if (i == K && j < K) v = 1.0;
            else if (i < K && j == K + 1) v = -r[i];
            else if (i == K + 1 && j < K) v = -r[j];
            else if ((i == K && j == K + 1) || (i == K + 1 && j == K)) v = 1.0 - sum_x;
            T[idx] = v;
        }
        __syncwarp();
        quadratic_program_warp(sDelta[warp], T, sPar[warp], K, 1, sD[warp], sTmp[warp],
                               sSwept[warp], lane);
        __syncwarp();
        if (lane == 0) {
            double b[KM];
            for (int k = 0; k < K; k++) b[k] = sPar[warp][k] + sDelta[warp][k];
            project_q_simplex_row<KM>(b, K, 1e-5);
            for (int k = 0; k < K; k++) Q_next[prob * K + k] = b[k];
        }
        __syncwarp();
    }
}

template <int KM, int WPB>
__global__ void __launch_bounds__(WPB * 32)
sqp_solve_p_warp_kernel(const double* __restrict__ XtX_p, const double* __restrict__ Xtz_p,
                        const double* __restrict__ P, double* __restrict__ P_next, int M, int K)
{
    constexpr int SZ = KM + 1;
    __shared__ double sT[WPB][SZ * SZ];
    __shared__ double sTmp[WPB][SZ];
    __shared__ double sD[WPB][SZ];
    __shared__ double sDelta[WPB][KM];
    __shared__ double sPar[WPB][KM];
    __shared__ int sSwept[WPB][KM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    double* T = sT[warp];
    const int sz = K + 1;

    for (int64_t prob = (int64_t)blockIdx.x * WPB + warp; prob < M; prob += (int64_t)gridDim.x * WPB) {
        const double* mq = XtX_p + prob * K * K;
        const double* r = Xtz_p + prob * K;
        for (int i = lane; i < K; i += 32) sPar[warp][i] = P[prob * K + i];
        for (int idx = lane; idx < sz * sz; idx += 32) {
            const int i = idx / sz, j = idx % sz;
            double v = 0.0;
            if (i < K && j < K) v = mq[i * K + j];
            else if (i < K && j == K) v = -r[i];
            else if (i == K && j < K) v = -r[j];
            T[idx] = v;
        }
        __syncwarp();
        quadratic_program_warp(sDelta[warp], T, sPar[warp], K, 0, sD[warp], sTmp[warp],
                               sSwept[warp], lane);
        __syncwarp();
        for (int k = lane; k < K; k += 32) {
            double val = sPar[warp][k] + sDelta[warp][k];
            if (val < 1e-5) val = 1e-5;
            if (val > 1.0 - 1e-5) val = 1.0 - 1e-5;
            P_next[prob * K + k] = val;
        }
        __syncwarp();
    }
}

static inline bool sqp_use_warp(int64_t K) {
    const char* v = std::getenv("ADAMIXTURE_SQP_WARP");
    // Small K (<= 8): per-thread tableau fits in L1; 8 < K <= 64: warp-cooperative smem.
    return K > 8 && K <= 64 && !(v && v[0] == '0');
}

static inline unsigned sqp_warp_blocks(int64_t n, int wpb, const torch::Tensor& t) {
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, t.get_device());
    if (sms <= 0) sms = 32;
    const int64_t need = (n + wpb - 1) / wpb;
    return (unsigned)std::max<int64_t>(1, std::min<int64_t>(need, (int64_t)sms * 64));
}

#define SQP_WARP_DISPATCH(K, MACRO)                 \
    if (K <= 16) { MACRO(16, 4); }                   \
    else if (K <= 32) { MACRO(32, 4); }              \
    else if (K <= 48) { MACRO(48, 2); }              \
    else { MACRO(64, 1); }

#define SQP_DISPATCH(K, MACRO)                      if (K <= 4) { MACRO(4); }                        else if (K <= 8) { MACRO(8); }                   else if (K <= 16) { MACRO(16); }                 else if (K <= 32) { MACRO(32); }                 else if (K <= 64) { MACRO(64); }                 else { MACRO(100); }

static inline int sqp_threads_for_k(int64_t K) {
    if (K <= 8) return 256;
    if (K <= 16) return 128;
    if (K <= 32) return 64;
    return 32;
}

torch::Tensor sqp_solve_q_cuda(
    const torch::Tensor& XtX_q,
    const torch::Tensor& Xtz_q,
    const torch::Tensor& Q,
    const torch::Tensor& v_kk,
    int64_t N, int64_t K)
{
    TORCH_CHECK(K >= 1 && K <= 100, "K must be between 1 and 100");
    
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(Q.device());
    torch::Tensor Q_next = torch::empty({N, K}, opts);
    
    if (sqp_use_warp(K)) {
#define SQP_QW(KM, WPB) do {                                                                            \
            const unsigned wblocks = sqp_warp_blocks(N, WPB, Q);                                        \
            sqp_solve_q_warp_kernel<KM, WPB><<<wblocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>( \
                XtX_q.data_ptr<double>(), Xtz_q.data_ptr<double>(), Q.data_ptr<double>(),               \
                Q_next.data_ptr<double>(), v_kk.data_ptr<double>(), (int)N, (int)K);                    \
        } while (0)
        SQP_WARP_DISPATCH(K, SQP_QW);
#undef SQP_QW
        return Q_next;
    }

    int threads = sqp_threads_for_k(K);
    int blocks = (N + threads - 1) / threads;
    
#define SQP_Q(KM) sqp_solve_q_kernel<KM><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(         XtX_q.data_ptr<double>(), Xtz_q.data_ptr<double>(), Q.data_ptr<double>(),                     Q_next.data_ptr<double>(), v_kk.data_ptr<double>(), (int)N, (int)K)
    SQP_DISPATCH(K, SQP_Q);
#undef SQP_Q
    
    return Q_next;
}

torch::Tensor sqp_solve_p_cuda(
    const torch::Tensor& XtX_p,
    const torch::Tensor& Xtz_p,
    const torch::Tensor& P,
    int64_t M, int64_t K)
{
    TORCH_CHECK(K >= 1 && K <= 100, "K must be between 1 and 100");
    
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(P.device());
    torch::Tensor P_next = torch::empty({M, K}, opts);
    
    if (sqp_use_warp(K)) {
#define SQP_PW(KM, WPB) do {                                                                            \
            const unsigned wblocks = sqp_warp_blocks(M, WPB, P);                                        \
            sqp_solve_p_warp_kernel<KM, WPB><<<wblocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>( \
                XtX_p.data_ptr<double>(), Xtz_p.data_ptr<double>(), P.data_ptr<double>(),               \
                P_next.data_ptr<double>(), (int)M, (int)K);                                             \
        } while (0)
        SQP_WARP_DISPATCH(K, SQP_PW);
#undef SQP_PW
        return P_next;
    }

    int threads = sqp_threads_for_k(K);
    int blocks = (M + threads - 1) / threads;
    
#define SQP_P(KM) sqp_solve_p_kernel<KM><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(         XtX_p.data_ptr<double>(), Xtz_p.data_ptr<double>(), P.data_ptr<double>(),                     P_next.data_ptr<double>(), (int)M, (int)K)
    SQP_DISPATCH(K, SQP_P);
#undef SQP_P
    
    return P_next;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sqp_solve_q_cuda", &sqp_solve_q_cuda, "SQP solve Q (CUDA)");
    m.def("sqp_solve_p_cuda", &sqp_solve_p_cuda, "SQP solve P (CUDA)");
}

TORCH_LIBRARY(sqp_kernel, m) {
    m.def("sqp_solve_q_cuda(Tensor XtX_q, Tensor Xtz_q, Tensor Q, Tensor v_kk, int N, int K) -> Tensor");
    m.def("sqp_solve_p_cuda(Tensor XtX_p, Tensor Xtz_p, Tensor P, int M, int K) -> Tensor");
}

TORCH_LIBRARY_IMPL(sqp_kernel, CUDA, m) {
    m.impl("sqp_solve_q_cuda", TORCH_FN(sqp_solve_q_cuda));
    m.impl("sqp_solve_p_cuda", TORCH_FN(sqp_solve_p_cuda));
}
