// Experimental P-pass variants (bench only; driven by bench/kexp/run_p_exp.py).
//
// p_exp: the former tiled P pass (8 lanes per SNP, shuffle reduction) with its tiling
// knobs as template parameters:
//   TN    individuals per shared-memory tile
//   ROWS  byte rows (4 SNPs each) per block = warps per block
//   HS2   two-level (per tile, then total) Hessian accumulation
//   QV    Q tile stored interleaved [j][k] (padded to 4) and read with 128-bit loads
//   MINB  __launch_bounds__ min blocks per SM (register cap)
//
// p_own: owner layout (one thread owns S SNPs and streams individuals), the layout now
// used by p_pass_own_kernel in adamixture/src/utils_c/cuda/fused_kernel.cu:
//   S     SNPs per thread (same byte row), TN tile size, HS2 as above
//   UB    unroll factor of the 4-individual inner loop
//   ABL   ablation: 1 drops the Hessian, 2 also the gradient (timing only; wrong output)
//   RQ    precompute q_k q_l per individual in shared memory (Hessian = one FMA per term)
//
// Both pin float(P) / float(1 - P) with an empty asm barrier; without it nvcc
// rematerialises them from the float64 P inside the hot loop (see RESULTS.md).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr float H_MIN = 1e-10f;

__device__ __forceinline__ float fast_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return fmaf(r, fmaf(-x, r, 1.0f), r);
}

template <int K, int NA>
__device__ __forceinline__ void hess_acc(float (&h)[NA], const float (&tq)[K], const float (&q)[K]) {
    int a = 0;
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
        for (int l = k; l < K; ++l) { h[a] = fmaf(tq[k], q[l], h[a]); ++a; }
}

template <int K, int TN, int ROWS, bool HS2, bool QV, int MINB>
__global__ void __launch_bounds__(ROWS * 32, MINB)
p_exp_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
             const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
             double* __restrict__ XtX, double* __restrict__ Xtz)
{
    constexpr int A = K * (K + 1) / 2;
    constexpr int KP = (K + 3) / 4 * 4;
    constexpr int NT = ROWS * 32;
    __shared__ __align__(16) float qs[QV ? TN * KP : K * TN];
    __shared__ uint8_t gs[ROWS][TN];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int nl = lane & 7;
    const int64_t n_rows_total = (m_count + 3) >> 2;
    const int64_t n_blocks_m = (n_rows_total + ROWS - 1) / ROWS;

    for (int64_t bm = blockIdx.x; bm < n_blocks_m; bm += gridDim.x) {
        const int64_t row0 = bm * ROWS;
        const int64_t row = row0 + warp;
        const int64_t m_local = row * 4 + sub;
        const bool valid = (row < n_rows_total) && (m_local < m_count);

        float p[K], o[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const double pv = valid ? __ldg(&P[(m_start + m_local) * K + k]) : 0.5;
            p[k] = (float)pv;
            o[k] = (float)(1.0 - pv);
            asm volatile("" : "+f"(p[k]), "+f"(o[k]));
        }
        float g_out[K], h_out[A];
#pragma unroll
        for (int k = 0; k < K; ++k) g_out[k] = 0.0f;
#pragma unroll
        for (int a2 = 0; a2 < A; ++a2) h_out[a2] = 0.0f;

        const int n_tiles = (int)((N + TN - 1) / TN);
        int tile = (int)(bm % n_tiles);
        for (int it = 0; it < n_tiles; ++it, tile = (tile + 1 == n_tiles) ? 0 : tile + 1) {
            const int64_t n0 = (int64_t)tile * TN;
            const int tn = (int)min((int64_t)TN, N - n0);
            __syncthreads();
            for (int idx = threadIdx.x; idx < K * TN; idx += NT) {
                const int k = idx / TN, j = idx % TN;
                const float v = (j < tn) ? __ldg(&Qt[(int64_t)k * N + n0 + j]) : 0.0f;
                if (QV) qs[j * KP + k] = v; else qs[k * TN + j] = v;
            }
            if (QV && KP > K) {
                for (int idx = threadIdx.x; idx < (KP - K) * TN; idx += NT)
                    qs[(idx / (KP - K)) * KP + K + idx % (KP - K)] = 0.0f;
            }
            for (int idx = threadIdx.x; idx < ROWS * TN; idx += NT) {
                const int r = idx / TN, j = idx % TN;
                const int64_t gr = row0 + r;
                gs[r][j] = (j < tn && gr < n_rows_total) ? __ldg(&G[gr * N + n0 + j]) : (uint8_t)0xFF;
            }
            __syncthreads();
            if (!valid) continue;

            float g_in[K];
            float h_in[HS2 ? A : 1];
#pragma unroll
            for (int k = 0; k < K; ++k) g_in[k] = 0.0f;
            if constexpr (HS2) {
#pragma unroll
                for (int a2 = 0; a2 < A; ++a2) h_in[a2] = 0.0f;
            }
            const int shift = 2 * sub;
#pragma unroll 4
            for (int j = nl; j < tn; j += 8) {
                const uint32_t g = ((uint32_t)gs[warp][j] >> shift) & 3u;
                float q[K];
                if constexpr (QV) {
                    const float4* r4 = reinterpret_cast<const float4*>(qs + j * KP);
#pragma unroll
                    for (int c = 0; c < KP / 4; ++c) {
                        const float4 v = r4[c];
                        if (4 * c + 0 < K) q[4 * c + 0] = v.x;
                        if (4 * c + 1 < K) q[4 * c + 1] = v.y;
                        if (4 * c + 2 < K) q[4 * c + 2] = v.z;
                        if (4 * c + 3 < K) q[4 * c + 3] = v.w;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < K; ++k) q[k] = qs[k * TN + j];
                }
                float h = 0.0f, omh = 0.0f;
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    h = fmaf(p[k], q[k], h);
                    omh = fmaf(o[k], q[k], omh);
                }
                h = fmaxf(h, H_MIN);
                omh = fmaxf(omh, H_MIN);
                const float ih = fast_rcp(h);
                const float io = fast_rcp(omh);
                const bool obs = (g != 3u);
                const float gf = obs ? (float)g : 0.0f;
                const float g2 = obs ? 2.0f - (float)g : 0.0f;
                const float ca = gf * ih;
                const float cb = g2 * io;
                const float c = ca - cb;
                const float w = fmaf(ca, ih, cb * io);
                float tq[K];
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    g_in[k] = fmaf(c, q[k], g_in[k]);
                    tq[k] = w * q[k];
                }
                if constexpr (HS2) hess_acc<K>(h_in, tq, q);
                else hess_acc<K>(h_out, tq, q);
            }
#pragma unroll
            for (int k = 0; k < K; ++k) g_out[k] += g_in[k];
            if constexpr (HS2) {
#pragma unroll
                for (int a2 = 0; a2 < A; ++a2) h_out[a2] += h_in[a2];
            }
        }

#pragma unroll
        for (int k = 0; k < K; ++k) {
            float r = g_out[k];
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            g_out[k] = r;
        }
#pragma unroll
        for (int a2 = 0; a2 < A; ++a2) {
            float r = h_out[a2];
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            h_out[a2] = r;
        }
        if (valid) {
            const int64_t m = m_start + m_local;
#pragma unroll
            for (int k = 0; k < K; ++k)
                if (((A + k) & 7) == nl) Xtz[m * K + k] = (double)g_out[k];
            int a2 = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
#pragma unroll
                for (int l = k; l < K; ++l) {
                    if ((a2 & 7) == nl) {
                        const double val = (double)h_out[a2];
                        XtX[(m * K + k) * K + l] = val;
                        XtX[(m * K + l) * K + k] = val;
                    }
                    ++a2;
                }
            }
        }
    }
}

int sm_count(const torch::Tensor& t) {
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, t.get_device());
    return sms > 0 ? sms : 32;
}

template <int K, int TN, int ROWS, bool HS2, bool QV, int MINB>
void launch(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
            int64_t m_start, int64_t m_count, torch::Tensor& XtX, torch::Tensor& Xtz, int64_t bpsm) {
    const int64_t N = G.size(1);
    const int64_t n_rows = (m_count + 3) / 4;
    const int64_t mblocks = (n_rows + ROWS - 1) / ROWS;
    const unsigned blocks = (unsigned)std::min<int64_t>(mblocks, (int64_t)sm_count(G) * bpsm);
    auto stream = at::cuda::getCurrentCUDAStream();
    p_exp_kernel<K, TN, ROWS, HS2, QV, MINB><<<blocks, ROWS * 32, 0, stream>>>(
        G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start, m_count,
        XtX.data_ptr<double>(), Xtz.data_ptr<double>());
}

#define VARIANTS(K)                                                     \
    case 0: launch<K, 256, 8, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 1: launch<K, 256, 8, false, false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;       \
    case 2: launch<K, 512, 8, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 3: launch<K, 256, 16, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;  \
    case 4: launch<K, 256, 8, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;    \
    case 5: launch<K, 256, 8, (K <= 7), false, 3>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 6: launch<K, 256, 8, false, true, 3>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;       \
    case 7: launch<K, 128, 8, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 8: launch<K, 512, 16, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 9: launch<K, 256, 4, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break;   \
    case 10: launch<K, 512, 4, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 11: launch<K, 512, 8, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 12: launch<K, 512, 4, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 13: launch<K, 1024, 4, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 14: launch<K, 256, 4, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 15: launch<K, 1024, 8, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 16: launch<K, 1024, 8, (K <= 7), false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 17: launch<K, 1024, 8, false, true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 18: launch<K, 1024, 16, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 19: launch<K, 768, 8, (K <= 7), true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 20: launch<K, 256, 8, true, false, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 21: launch<K, 512, 4, true, true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 22: launch<K, 1024, 4, true, true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    case 23: launch<K, 1024, 8, true, true, 1>(G, P, Qt, ms, mc, XtX, Xtz, bpsm); break; \
    default: TORCH_CHECK(false, "unknown variant");

// "Owner" layout (mirror of q_pass_kernel): each of the 128 threads owns S SNPs of
// one byte row (p and 1-p in registers) and streams the individuals of its block's
// chunk. Q rows are read from shared memory as broadcasts (all lanes same j), the
// genotype tile as 32-bit words (4 individuals). Blocks along y split the
// individuals; with gridDim.y > 1 results are atomically added (buffers zeroed).
template <int K, int S, int TN, bool HS2, int UB = 4, int ABL = 0, bool RQ = false>
__global__ void __launch_bounds__(128)
p_own_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
             const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
             int tiles_per_chunk, double* __restrict__ XtX, double* __restrict__ Xtz)
{
    constexpr int A = K * (K + 1) / 2;
    constexpr int KP = (K + 3) / 4 * 4;
    constexpr int AP = (A + 3) / 4 * 4;
    constexpr int TPR = 4 / S;              // threads per byte row
    constexpr int RB = 128 / TPR;           // byte rows per block
    constexpr int GW = TN / 4 + 1;          // padded words per genotype row
    __shared__ __align__(16) float qs[TN * KP];
    __shared__ __align__(16) float rs[RQ ? TN * AP : 4];   // q_k q_l per individual
    __shared__ uint32_t gs[RB * GW];

    const int t = threadIdx.x;
    const int rl = t / TPR;
    const int sub0 = (t % TPR) * S;
    const int64_t n_rows_total = (m_count + 3) >> 2;
    const int64_t row0 = (int64_t)blockIdx.x * RB;
    const int64_t row = row0 + rl;
    const int n_tiles = (int)((N + TN - 1) / TN);
    const int tile0 = blockIdx.y * tiles_per_chunk;
    const int tile1 = min(n_tiles, tile0 + tiles_per_chunk);

    float p[S][K], o[S][K];
    bool valid[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int64_t ml = row * 4 + sub0 + s;
        valid[s] = (row < n_rows_total) && (ml < m_count);
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const double pv = valid[s] ? __ldg(&P[(m_start + ml) * K + k]) : 0.5;
            p[s][k] = (float)pv;
            o[s][k] = (float)(1.0 - pv);
            asm volatile("" : "+f"(p[s][k]), "+f"(o[s][k]));
        }
    }
    float g_out[S][K], h_out[S][A];
#pragma unroll
    for (int s = 0; s < S; ++s) {
#pragma unroll
        for (int k = 0; k < K; ++k) g_out[s][k] = 0.0f;
#pragma unroll
        for (int a = 0; a < A; ++a) h_out[s][a] = 0.0f;
    }

    for (int tile = tile0; tile < tile1; ++tile) {
        const int64_t n0 = (int64_t)tile * TN;
        const int tn = (int)min((int64_t)TN, N - n0);
        __syncthreads();
        for (int idx = t; idx < KP * TN; idx += 128) {
            const int k = idx / TN, j = idx % TN;
            qs[j * KP + k] = (k < K && j < tn) ? __ldg(&Qt[(int64_t)k * N + n0 + j]) : 0.0f;
        }
        for (int idx = t; idx < RB * (TN / 4); idx += 128) {
            const int r = idx / (TN / 4), w = idx % (TN / 4);
            const int64_t gr = row0 + r;
            uint32_t v = 0xFFFFFFFFu;
            if (gr < n_rows_total) {
                const uint8_t* src = G + gr * N + n0 + 4 * w;
                const int left = tn - 4 * w;
                if (left >= 4) {
                    v = (uint32_t)__ldg(src) | ((uint32_t)__ldg(src + 1) << 8) |
                        ((uint32_t)__ldg(src + 2) << 16) | ((uint32_t)__ldg(src + 3) << 24);
                } else {
                    for (int b = 0; b < left; ++b)
                        v = (v & ~(0xFFu << (8 * b))) | ((uint32_t)__ldg(src + b) << (8 * b));
                }
            }
            gs[r * GW + w] = v;
        }
        __syncthreads();
        if constexpr (RQ) {
            for (int j = t; j < TN; j += 128) {
                float qq[K];
#pragma unroll
                for (int k = 0; k < K; ++k) qq[k] = qs[j * KP + k];
                int a = 0;
#pragma unroll
                for (int k = 0; k < K; ++k)
#pragma unroll
                    for (int l = k; l < K; ++l) rs[j * AP + (a++)] = qq[k] * qq[l];
#pragma unroll
                for (int a2 = A; a2 < AP; ++a2) rs[j * AP + a2] = 0.0f;
            }
            __syncthreads();
        }

        float g_in[S][K];
        float h_in[S][HS2 ? A : 1];
#pragma unroll
        for (int s = 0; s < S; ++s) {
#pragma unroll
            for (int k = 0; k < K; ++k) g_in[s][k] = 0.0f;
            if constexpr (HS2) {
#pragma unroll
                for (int a = 0; a < A; ++a) h_in[s][a] = 0.0f;
            }
        }
        const int nw = (tn + 3) >> 2;
        for (int w = 0; w < nw; ++w) {
            const uint32_t gw = gs[rl * GW + w];
#pragma unroll UB
            for (int b = 0; b < 4; ++b) {
                float q[K];
                const float4* r4 = reinterpret_cast<const float4*>(qs + (4 * w + b) * KP);
#pragma unroll
                for (int c = 0; c < KP / 4; ++c) {
                    const float4 v = r4[c];
                    if (4 * c + 0 < K) q[4 * c + 0] = v.x;
                    if (4 * c + 1 < K) q[4 * c + 1] = v.y;
                    if (4 * c + 2 < K) q[4 * c + 2] = v.z;
                    if (4 * c + 3 < K) q[4 * c + 3] = v.w;
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const uint32_t g = (gw >> (8 * b + 2 * (sub0 + s))) & 3u;
                    float h = 0.0f, omh = 0.0f;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        h = fmaf(p[s][k], q[k], h);
                        omh = fmaf(o[s][k], q[k], omh);
                    }
                    h = fmaxf(h, H_MIN);
                    omh = fmaxf(omh, H_MIN);
                    const float ih = fast_rcp(h);
                    const float io = fast_rcp(omh);
                    const bool obs = (g != 3u);
                    const float gf = obs ? (float)g : 0.0f;
                    const float g2 = obs ? 2.0f - (float)g : 0.0f;
                    const float ca = gf * ih;
                    const float cb = g2 * io;
                    const float c = ca - cb;
                    const float wgt = fmaf(ca, ih, cb * io);
                    float tq[K];
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        if constexpr (ABL < 2) g_in[s][k] = fmaf(c, q[k], g_in[s][k]); else if (k == 0) g_in[s][0] += c;
                        tq[k] = wgt * q[k];
                    }
                    if constexpr (ABL >= 1) { if (wgt == 12345.f) h_out[s][0] += tq[0]; }  // keep wgt live
                    else if constexpr (RQ) {
                        const float4* R4 = reinterpret_cast<const float4*>(rs + (4 * w + b) * AP);
#pragma unroll
                        for (int c4 = 0; c4 < AP / 4; ++c4) {
                            const float4 r = R4[c4];
                            float* hh = HS2 ? h_in[s] : h_out[s];
                            if (4 * c4 + 0 < A) hh[4 * c4 + 0] = fmaf(wgt, r.x, hh[4 * c4 + 0]);
                            if (4 * c4 + 1 < A) hh[4 * c4 + 1] = fmaf(wgt, r.y, hh[4 * c4 + 1]);
                            if (4 * c4 + 2 < A) hh[4 * c4 + 2] = fmaf(wgt, r.z, hh[4 * c4 + 2]);
                            if (4 * c4 + 3 < A) hh[4 * c4 + 3] = fmaf(wgt, r.w, hh[4 * c4 + 3]);
                        }
                    }
                    else if constexpr (HS2) hess_acc<K>(h_in[s], tq, q);
                    else hess_acc<K>(h_out[s], tq, q);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
#pragma unroll
            for (int k = 0; k < K; ++k) g_out[s][k] += g_in[s][k];
            if constexpr (HS2) {
#pragma unroll
                for (int a = 0; a < A; ++a) h_out[s][a] += h_in[s][a];
            }
        }
    }

    const bool acc = gridDim.y > 1;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        if (!valid[s]) continue;
        const int64_t m = m_start + row * 4 + sub0 + s;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            if (acc) atomicAdd(&Xtz[m * K + k], (double)g_out[s][k]);
            else Xtz[m * K + k] = (double)g_out[s][k];
        }
        int a = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
            for (int l = k; l < K; ++l) {
                const double v = (double)h_out[s][a++];
                if (acc) {
                    atomicAdd(&XtX[(m * K + k) * K + l], v);
                    if (l != k) atomicAdd(&XtX[(m * K + l) * K + k], v);
                } else {
                    XtX[(m * K + k) * K + l] = v;
                    XtX[(m * K + l) * K + k] = v;
                }
            }
        }
    }
}

template <int K, int S, int TN, bool HS2, int UB = 4, int ABL = 0, bool RQ = false>
void launch_own(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
                int64_t m_start, int64_t m_count, torch::Tensor& XtX, torch::Tensor& Xtz, int64_t ny) {
    const int64_t N = G.size(1);
    const int64_t n_rows = (m_count + 3) / 4;
    constexpr int RB = 128 / (4 / S);
    const int64_t bx = (n_rows + RB - 1) / RB;
    const int n_tiles = (int)((N + TN - 1) / TN);
    if (ny <= 0) {
        const int64_t target = (int64_t)sm_count(G) * 8;
        ny = std::max<int64_t>(1, std::min<int64_t>(n_tiles, (target + bx - 1) / bx));
    }
    ny = std::min<int64_t>(ny, n_tiles);
    const int tpc = (int)((n_tiles + ny - 1) / ny);
    ny = (n_tiles + tpc - 1) / tpc;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (ny > 1) {
        XtX.narrow(0, m_start, m_count).zero_();
        Xtz.narrow(0, m_start, m_count).zero_();
    }
    dim3 grid((unsigned)bx, (unsigned)ny);
    p_own_kernel<K, S, TN, HS2, UB, ABL, RQ><<<grid, 128, 0, stream>>>(
        G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start, m_count, tpc,
        XtX.data_ptr<double>(), Xtz.data_ptr<double>());
}

#define OWN_VARIANTS(K)                                                                        \
    case 0: launch_own<K, 1, 256, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 1: launch_own<K, 2, 256, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 2: launch_own<K, 4, 256, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 3: launch_own<K, 1, 512, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 4: launch_own<K, 2, 384, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 5: launch_own<K, 1, 256, false>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;               \
    case 6: launch_own<K, 2, 256, false>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;               \
    case 7: launch_own<K, 4, 128, (K <= 7)>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;            \
    case 8: launch_own<K, 1, 256, (K <= 7), 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;          \
    case 9: launch_own<K, 1, 256, (K <= 7), 2>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;          \
    case 10: launch_own<K, 1, 512, (K <= 7), 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;         \
    case 11: launch_own<K, 1, 512, (K <= 7), 2>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;         \
    case 12: launch_own<K, 4, 128, (K <= 7), 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;         \
    case 13: launch_own<K, 2, 256, (K <= 7), 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;         \
    case 14: launch_own<K, 1, 256, (K <= 7), 4, 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;      \
    case 15: launch_own<K, 1, 256, (K <= 7), 4, 2>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;      \
    case 16: launch_own<K, 4, 128, (K <= 7), 4, 1>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;      \
    case 17: launch_own<K, 1, 128, (K <= 7), 4, 0, true>(G, P, Qt, ms, mc, XtX, Xtz, ny); break; \
    case 18: launch_own<K, 2, 128, (K <= 7), 4, 0, true>(G, P, Qt, ms, mc, XtX, Xtz, ny); break; \
    case 19: launch_own<K, 4, 64, (K <= 7), 4, 0, true>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;  \
    case 20: launch_own<K, 1, 128, false, 4, 0, true>(G, P, Qt, ms, mc, XtX, Xtz, ny); break;    \
    default: TORCH_CHECK(false, "unknown own variant");

}  // namespace

void p_own(torch::Tensor G, torch::Tensor P, torch::Tensor Qt, int64_t ms, int64_t mc,
           torch::Tensor XtX, torch::Tensor Xtz, int64_t variant, int64_t ny) {
    const int64_t K = P.size(1);
    if (K == 5) {
        switch (variant) { OWN_VARIANTS(5) }
    } else if (K == 8) {
        switch (variant) { OWN_VARIANTS(8) }
    } else if (K == 3) {
        switch (variant) { OWN_VARIANTS(3) }
    } else {
        TORCH_CHECK(false, "p_own built for K = 3, 5, 8");
    }
}

void p_exp(torch::Tensor G, torch::Tensor P, torch::Tensor Qt, int64_t ms, int64_t mc,
           torch::Tensor XtX, torch::Tensor Xtz, int64_t variant, int64_t bpsm) {
    const int64_t K = P.size(1);
    if (K == 5) {
        switch (variant) { VARIANTS(5) }
    } else if (K == 8) {
        switch (variant) { VARIANTS(8) }
    } else if (K == 3) {
        switch (variant) { VARIANTS(3) }
    } else {
        TORCH_CHECK(false, "p_exp built for K = 3, 5, 8");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("p_exp", &p_exp, "experimental P pass");
    m.def("p_own", &p_own, "owner-layout P pass");
}
