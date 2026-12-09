#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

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
        const double inv_p = 1.0 / W[i * K2 + i];
        __syncthreads();
        for (int c = threadIdx.x; c < K2; c += blockDim.x) W[i * K2 + c] *= inv_p;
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

    if (K <= 8)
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
