// Fused CUDA kernels for ADAMIXTURE on 2-bit packed genotypes.
//
// Each kernel reads the packed genotype matrix directly (no unpacked uint8 / float64
// chunk is materialised), computes the per-entry likelihood terms in float32 and
// accumulates them per thread in float32 over bounded SNP ranges before reducing
// across threads/blocks into float64 outputs.
//
// Numerical notes:
//  * Both h = sum_k P_mk Q_nk and (1 - h) = sum_k (1 - P_mk) Q_nk are formed directly
//    from P and (1 - P) (Q rows sum to one), so each keeps full float32 *relative*
//    precision even when h is close to 0 or 1.  This avoids the catastrophic
//    cancellation of computing 1 - h in float32.
//  * The (1 - P)(1 - P)^T Hessian term is accumulated explicitly, never expanded.
//
// Packed layout (shared with pack2bit.cu): byte row r = m / 4, column n contiguous,
// SNP m stored at bits 2 * (m % 4). Value 3 means missing.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

#define FK_MAX_K 16

namespace {

constexpr float H_MIN = 1e-10f;

// Reciprocal via the hardware approximation plus one Newton step (<= ~1 ulp).
// __frcp_rn (IEEE round-to-nearest) expands to a much longer slow-path sequence.
// Inputs here are always normal floats in [1e-10, 1].
__device__ __forceinline__ float fast_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return fmaf(r, fmaf(-x, r, 1.0f), r);
}

// Opaque register barrier. Kernels that keep float(P) and float(1 - P) in registers
// across a long loop must pin them: otherwise, under register pressure, nvcc
// rematerialises them inside the loop from the float64 P (DADD + F2F per element; FP64
// runs at 1/64 rate on consumer GPUs), which made the P pass 2-4x slower for K >= 5.
__device__ __forceinline__ void pin_reg(float& x) { asm volatile("" : "+f"(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// --------------------------------------------------------------------------------
// Q pass: per individual n, sum over SNPs m of
//   Xtz[n,k]   += ca * P_mk + cb * (1 - P_mk)
//   XtX[n,k,l] += (ca / h) P_mk P_ml + (cb / (1-h)) (1-P_mk)(1-P_ml)
// with ca = g / h, cb = (2 - g) / (1 - h).
// Grid: x over groups of 128 * NI individuals (NI per thread, strided by 128 so the
// byte loads stay coalesced), y over SNP ranges of `snps_per_block`. Each P / (1-P)
// row is read from shared memory with 128-bit loads and reused for NI individuals.
// --------------------------------------------------------------------------------
template <int K> struct KPad { static constexpr int value = (K + 3) / 4 * 4; };

template <int K>
__device__ __forceinline__ void load_row(const float* __restrict__ row, float (&out)[K]) {
    constexpr int KP = KPad<K>::value;
    const float4* r4 = reinterpret_cast<const float4*>(row);
#pragma unroll
    for (int c = 0; c < KP / 4; ++c) {
        const float4 v = r4[c];
        if (4 * c + 0 < K) out[4 * c + 0] = v.x;
        if (4 * c + 1 < K) out[4 * c + 1] = v.y;
        if (4 * c + 2 < K) out[4 * c + 2] = v.z;
        if (4 * c + 3 < K) out[4 * c + 3] = v.w;
    }
}

// Stage rows [t0, t0 + tl) of P (float64, global) as float P and (1 - P) in smem.
template <int K, int TILE>
__device__ __forceinline__ void stage_p_tile(const double* __restrict__ P, int64_t m_first,
                                             int tl, float (*Ps)[KPad<K>::value],
                                             float (*Os)[KPad<K>::value]) {
    for (int idx = threadIdx.x; idx < tl * K; idx += blockDim.x) {
        const int i = idx / K, k = idx % K;
        const double p = P[(m_first + i) * K + k];
        Ps[i][k] = (float)p;
        Os[i][k] = (float)(1.0 - p);
    }
}

template <int K, int TILE, int NI>
__global__ void __launch_bounds__(128)
q_pass_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
              const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
              int64_t snps_per_block, double* __restrict__ XtX, double* __restrict__ Xtz)
{
    constexpr int A = K * (K + 1) / 2;
    constexpr int KP = KPad<K>::value;
    __shared__ __align__(16) float Ps[TILE][KP];
    __shared__ __align__(16) float Os[TILE][KP];

    const int64_t nbase = (int64_t)blockIdx.x * blockDim.x * NI + threadIdx.x;
    const int64_t b0 = (int64_t)blockIdx.y * snps_per_block;
    const int64_t b1 = min(b0 + snps_per_block, m_count);

    float q[NI][K];
    bool act[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int64_t n = nbase + (int64_t)u * blockDim.x;
        act[u] = n < N;
#pragma unroll
        for (int k = 0; k < K; ++k) q[u][k] = act[u] ? Qt[(int64_t)k * N + n] : 0.0f;
    }
    const bool any_active = act[0];

    float gr[NI][K];
    float hs[NI][A];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
#pragma unroll
        for (int k = 0; k < K; ++k) gr[u][k] = 0.0f;
#pragma unroll
        for (int a = 0; a < A; ++a) hs[u][a] = 0.0f;
    }

    for (int64_t t0 = b0; t0 < b1; t0 += TILE) {
        const int tl = (int)min((int64_t)TILE, b1 - t0);
        __syncthreads();
        stage_p_tile<K, TILE>(P, m_start + t0, tl, Ps, Os);
        __syncthreads();
        if (!any_active) continue;

        for (int i0 = 0; i0 < tl; i0 += 4) {
            // t0 and b0 are multiples of 4 so i0 starts a byte.
            uint32_t bytes[NI];
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int64_t n = nbase + (int64_t)u * blockDim.x;
                bytes[u] = act[u] ? (uint32_t)G[((t0 + i0) >> 2) * N + n] : 0xFFu;
            }
            const int sub = min(4, tl - i0);
            for (int s = 0; s < sub; ++s) {
                const int i = i0 + s;
                float pk[K], ok[K];
                load_row<K>(Ps[i], pk);
                load_row<K>(Os[i], ok);
#pragma unroll
                for (int u = 0; u < NI; ++u) {
                    const uint32_t g = (bytes[u] >> (2 * s)) & 3u;
                    float h = 0.0f, omh = 0.0f;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        h = fmaf(pk[k], q[u][k], h);
                        omh = fmaf(ok[k], q[u][k], omh);
                    }
                    h = fmaxf(h, H_MIN);
                    omh = fmaxf(omh, H_MIN);
                    const float ih = fast_rcp(h);
                    const float io = fast_rcp(omh);
                    // Branchless missing-genotype handling (g == 3 contributes nothing).
                    const bool obs = (g != 3u);
                    const float gf = obs ? (float)g : 0.0f;
                    const float g2 = obs ? 2.0f - (float)g : 0.0f;
                    const float ca = gf * ih;
                    const float cb = g2 * io;
                    const float w1 = ca * ih;
                    const float w2 = cb * io;
                    float tp[K], to[K];
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        gr[u][k] = fmaf(ca, pk[k], fmaf(cb, ok[k], gr[u][k]));
                        tp[k] = w1 * pk[k];
                        to[k] = w2 * ok[k];
                    }
                    int a = 0;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
#pragma unroll
                        for (int l = k; l < K; ++l) {
                            hs[u][a] = fmaf(tp[k], pk[l], fmaf(to[k], ok[l], hs[u][a]));
                            ++a;
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int u = 0; u < NI; ++u) {
        if (!act[u]) continue;
        const int64_t n = nbase + (int64_t)u * blockDim.x;
#pragma unroll
        for (int k = 0; k < K; ++k) atomicAdd(&Xtz[n * K + k], (double)gr[u][k]);
        int a = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
            for (int l = k; l < K; ++l) {
                const double v = (double)hs[u][a++];
                atomicAdd(&XtX[(n * K + k) * K + l], v);
                if (l != k) atomicAdd(&XtX[(n * K + l) * K + k], v);
            }
        }
    }
}

// P pass accumulation: gradient terms change sign (they cancel near convergence), so
// they are summed in two levels: a float partial per individual tile, then a float sum
// of the tile partials. Hessian terms are all >= 0, so plain float accumulation is
// benign; for K <= 7 it also uses two levels, for larger K a single level keeps the
// accumulators in registers.
template <int K, int NA>
__device__ __forceinline__ void hess_acc(float (&h)[NA], const float (&tq)[K], const float (&q)[K]) {
    static_assert(NA >= K * (K + 1) / 2, "Hessian accumulator too small");
    int a = 0;
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
        for (int l = k; l < K; ++l) { h[a] = fmaf(tq[k], q[l], h[a]); ++a; }
}

// Owner-layout SNP passes (P pass, Adam-EM A/B pass), the mirror of q_pass_kernel:
// each of the 128 threads owns one SNP (float P and 1 - P pinned in registers) and
// streams the individuals of its block's chunk in tiles of PO_TN. The Q tile is stored
// interleaved [j][KP] and read as broadcast float4 loads (every lane reads the same
// individual); the genotype tile is stored as 32-bit words (4 individuals) with one
// padding word per row, so the 8 byte rows a warp touches hit distinct banks. No
// cross-lane reduction is needed. Blocks along y split the individuals when there are
// too few SNP blocks to fill the GPU; the results are then atomically added into
// zeroed rows (see own_grid).
constexpr int PO_TN = 256;
constexpr int PO_RB = 32;              // byte rows per block (128 SNPs)
constexpr int PO_GW = PO_TN / 4 + 1;   // padded 32-bit words per genotype row

// Stage individuals [n0, n0 + tn) of Q (interleaved, zero padded) and of byte rows
// [row0, row0 + PO_RB) of G (padding = 0xFF = missing) into shared memory.
template <int K>
__device__ __forceinline__ void own_stage_tile(const uint8_t* __restrict__ G,
                                               const float* __restrict__ Qt, int64_t N,
                                               int64_t n0, int tn, int64_t row0,
                                               int64_t n_rows_total, float* qs, uint32_t* gs) {
    constexpr int KP = KPad<K>::value;
    const int t = threadIdx.x;
    for (int idx = t; idx < KP * PO_TN; idx += 128) {
        const int k = idx / PO_TN, j = idx % PO_TN;
        qs[j * KP + k] = (k < K && j < tn) ? __ldg(&Qt[(int64_t)k * N + n0 + j]) : 0.0f;
    }
    for (int idx = t; idx < PO_RB * (PO_TN / 4); idx += 128) {
        const int r = idx / (PO_TN / 4), w = idx % (PO_TN / 4);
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
        gs[r * PO_GW + w] = v;
    }
}

template <int K>
__global__ void __launch_bounds__(128)
p_pass_own_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
                  const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
                  int tiles_per_chunk, double* __restrict__ XtX, double* __restrict__ Xtz)
{
    constexpr int A = K * (K + 1) / 2;
    constexpr int KP = KPad<K>::value;
    constexpr bool HS2 = (K <= 7);
    constexpr int TN = PO_TN;
    __shared__ __align__(16) float qs[TN * KP];
    __shared__ uint32_t gs[PO_RB * PO_GW];

    const int t = threadIdx.x;
    const int rl = t >> 2;
    const int shift = 2 * (t & 3);
    const int64_t n_rows_total = (m_count + 3) >> 2;
    const int64_t row0 = (int64_t)blockIdx.x * PO_RB;
    const int64_t m_local = (row0 + rl) * 4 + (t & 3);
    const bool valid = m_local < m_count;
    const int n_tiles = (int)((N + TN - 1) / TN);
    const int tile0 = blockIdx.y * tiles_per_chunk;
    const int tile1 = min(n_tiles, tile0 + tiles_per_chunk);

    float p[K], o[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const double pv = valid ? __ldg(&P[(m_start + m_local) * K + k]) : 0.5;
        p[k] = (float)pv;
        o[k] = (float)(1.0 - pv);
        pin_reg(p[k]);
        pin_reg(o[k]);
    }
    float g_out[K], h_out[A];
#pragma unroll
    for (int k = 0; k < K; ++k) g_out[k] = 0.0f;
#pragma unroll
    for (int a = 0; a < A; ++a) h_out[a] = 0.0f;

    for (int tile = tile0; tile < tile1; ++tile) {
        const int64_t n0 = (int64_t)tile * TN;
        const int tn = (int)min((int64_t)TN, N - n0);
        __syncthreads();
        own_stage_tile<K>(G, Qt, N, n0, tn, row0, n_rows_total, qs, gs);
        __syncthreads();
        if (!valid) continue;

        float g_in[K];
        float h_in[HS2 ? A : 1];
#pragma unroll
        for (int k = 0; k < K; ++k) g_in[k] = 0.0f;
        if constexpr (HS2) {
#pragma unroll
            for (int a = 0; a < A; ++a) h_in[a] = 0.0f;
        }
        const int nw = (tn + 3) >> 2;
        for (int w = 0; w < nw; ++w) {
            const uint32_t gw = gs[rl * PO_GW + w] >> shift;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float q[K];
                load_row<K>(qs + (4 * w + b) * KP, q);
                const uint32_t g = (gw >> (8 * b)) & 3u;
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
                // Branchless missing-genotype handling (g == 3 contributes nothing).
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
                    g_in[k] = fmaf(c, q[k], g_in[k]);
                    tq[k] = wgt * q[k];
                }
                if constexpr (HS2) hess_acc<K>(h_in, tq, q);
                else hess_acc<K>(h_out, tq, q);
            }
        }
#pragma unroll
        for (int k = 0; k < K; ++k) g_out[k] += g_in[k];
        if constexpr (HS2) {
#pragma unroll
            for (int a = 0; a < A; ++a) h_out[a] += h_in[a];
        }
    }

    if (!valid) return;
    const bool acc = gridDim.y > 1;
    const int64_t m = m_start + m_local;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (acc) atomicAdd(&Xtz[m * K + k], (double)g_out[k]);
        else Xtz[m * K + k] = (double)g_out[k];
    }
    int a = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
#pragma unroll
        for (int l = k; l < K; ++l) {
            const double v = (double)h_out[a++];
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

// --------------------------------------------------------------------------------
// Log-likelihood: sum over observed entries of g log h + (2 - g) log(1 - h).
// Same geometry as the Q pass (NI individuals per thread). Kahan float partial sums
// per SNP tile, double across tiles / threads / blocks.
//
// Inputs are split into float hi + lo pairs (P, 1 - P and Q). Rounding P and 1 - P
// to float independently makes h + (1 - h) != sum_k q_k by ~1e-8, and that error is
// shared by every individual of a SNP (and every SNP of an individual), so it enters
// the log-likelihood at first order with an O(N) / O(M) coefficient: about +-0.1
// units of noise between nearby points at 1e9 entries, enough to blur the solver
// convergence test. With hi/lo inputs, h and 1 - h are consistent to ~1e-14 and the
// remaining per-entry rounding is independent and averages out.
// Qt2 is (2K x N): rows [0, K) = float(Q^T), rows [K, 2K) = float(Q^T - hi).
// --------------------------------------------------------------------------------
template <int K, int TILE, int NI>
__global__ void __launch_bounds__(128)
loglik_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
              const float* __restrict__ Qt2, int64_t N, int64_t m_start, int64_t m_count,
              int64_t snps_per_block, double* __restrict__ out)
{
    constexpr int KP = KPad<K>::value;
    __shared__ __align__(16) float Ph[TILE][KP];
    __shared__ __align__(16) float Pl[TILE][KP];
    __shared__ __align__(16) float Oh[TILE][KP];
    __shared__ __align__(16) float Ol[TILE][KP];
    __shared__ double red[32];

    const int64_t nbase = (int64_t)blockIdx.x * blockDim.x * NI + threadIdx.x;
    const int64_t b0 = (int64_t)blockIdx.y * snps_per_block;
    const int64_t b1 = min(b0 + snps_per_block, m_count);

    float qh[NI][K], ql[NI][K];
    bool act[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int64_t n = nbase + (int64_t)u * blockDim.x;
        act[u] = n < N;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            qh[u][k] = act[u] ? Qt2[(int64_t)k * N + n] : 0.5f;
            ql[u][k] = act[u] ? Qt2[(int64_t)(K + k) * N + n] : 0.0f;
        }
    }

    double tot = 0.0;
    for (int64_t t0 = b0; t0 < b1; t0 += TILE) {
        const int tl = (int)min((int64_t)TILE, b1 - t0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < tl * K; idx += blockDim.x) {
            const int i = idx / K, k = idx % K;
            const double p = P[(m_start + t0 + i) * K + k];
            const double o = 1.0 - p;
            const float ph = (float)p, oh = (float)o;
            Ph[i][k] = ph;
            Pl[i][k] = (float)(p - (double)ph);
            Oh[i][k] = oh;
            Ol[i][k] = (float)(o - (double)oh);
        }
        __syncthreads();
        if (!act[0]) continue;
        // Kahan-compensated float sum: plain float partial sums made the solver's
        // log-likelihood comparisons noisy (~0.5 units at 1e9 entries).
        float part = 0.0f, comp = 0.0f;
        for (int i0 = 0; i0 < tl; i0 += 4) {
            uint32_t bytes[NI];
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int64_t n = nbase + (int64_t)u * blockDim.x;
                bytes[u] = act[u] ? (uint32_t)G[((t0 + i0) >> 2) * N + n] : 0xFFu;
            }
            const int sub = min(4, tl - i0);
            for (int s = 0; s < sub; ++s) {
                const int i = i0 + s;
                float ph[K], pl[K], oh[K], ol[K];
                load_row<K>(Ph[i], ph);
                load_row<K>(Pl[i], pl);
                load_row<K>(Oh[i], oh);
                load_row<K>(Ol[i], ol);
#pragma unroll
                for (int u = 0; u < NI; ++u) {
                    const uint32_t g = (bytes[u] >> (2 * s)) & 3u;
                    // Small cross terms first, then the hi * hi products.
                    float h = 0.0f, omh = 0.0f;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        h = fmaf(ph[k], ql[u][k], fmaf(pl[k], qh[u][k], h));
                        omh = fmaf(oh[k], ql[u][k], fmaf(ol[k], qh[u][k], omh));
                    }
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        h = fmaf(ph[k], qh[u][k], h);
                        omh = fmaf(oh[k], qh[u][k], omh);
                    }
                    h = fmaxf(h, H_MIN);
                    omh = fmaxf(omh, H_MIN);
                    // g log h + (2-g) log(1-h) with a single (accurate) logf:
                    //   g=0: 2 log(1-h), g=1: log(h (1-h)), g=2: 2 log h; missing -> 0.
                    // h, 1-h >= 1e-10 so the product cannot underflow.
                    const float x = (g == 0u) ? omh : ((g == 2u) ? h : h * omh);
                    const float c = (g == 3u) ? 0.0f : ((g == 1u) ? 1.0f : 2.0f);
                    const float y = fmaf(c, logf(x), -comp);
                    const float t = part + y;
                    comp = (t - part) - y;
                    part = t;
                }
            }
        }
        tot += (double)part - (double)comp;
    }

    tot = warp_sum_d(tot);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = tot;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) s += red[w];
        atomicAdd(out, s);
    }
}

// --------------------------------------------------------------------------------
// Adam-EM sufficient statistics (A, B per SNP; T per individual).
//   rec = clamp(P Q^T, 1e-5, 1-1e-5); a = g/rec, b = (2-g)/(1-rec)  (masked)
//   A[m,k] = sum_n a Q_nk ; B[m,k] = sum_n b Q_nk
//   T[n,k] = sum_m (a - b) P_mk + b = sum_m a P_mk + b (1 - P_mk)
// A/B use the owner-layout P-pass geometry, T the Q-pass geometry (NI individuals per
// thread). The T kernel can also count observed genotypes per individual.
// --------------------------------------------------------------------------------
constexpr float EM_LO = 1e-5f;
constexpr float EM_HI = 1.0f - 1e-5f;

template <int K, int TILE, int NI>
__global__ void __launch_bounds__(128)
em_t_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
            const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
            int64_t snps_per_block, double* __restrict__ T, double* __restrict__ cnt)
{
    constexpr int KP = KPad<K>::value;
    __shared__ __align__(16) float Ps[TILE][KP];
    __shared__ __align__(16) float Os[TILE][KP];

    const int64_t nbase = (int64_t)blockIdx.x * blockDim.x * NI + threadIdx.x;
    const int64_t b0 = (int64_t)blockIdx.y * snps_per_block;
    const int64_t b1 = min(b0 + snps_per_block, m_count);

    float q[NI][K], acc[NI][K];
    bool act[NI];
    uint32_t nobs[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int64_t n = nbase + (int64_t)u * blockDim.x;
        act[u] = n < N;
        nobs[u] = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            q[u][k] = act[u] ? Qt[(int64_t)k * N + n] : 0.0f;
            acc[u][k] = 0.0f;
        }
    }

    for (int64_t t0 = b0; t0 < b1; t0 += TILE) {
        const int tl = (int)min((int64_t)TILE, b1 - t0);
        __syncthreads();
        stage_p_tile<K, TILE>(P, m_start + t0, tl, Ps, Os);
        __syncthreads();
        if (!act[0]) continue;
        for (int i0 = 0; i0 < tl; i0 += 4) {
            uint32_t bytes[NI];
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int64_t n = nbase + (int64_t)u * blockDim.x;
                bytes[u] = act[u] ? (uint32_t)G[((t0 + i0) >> 2) * N + n] : 0xFFu;
            }
            const int sub = min(4, tl - i0);
            for (int s = 0; s < sub; ++s) {
                const int i = i0 + s;
                float pk[K], ok[K];
                load_row<K>(Ps[i], pk);
                load_row<K>(Os[i], ok);
#pragma unroll
                for (int u = 0; u < NI; ++u) {
                    const uint32_t g = (bytes[u] >> (2 * s)) & 3u;
                    float h = 0.0f, omh = 0.0f;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        h = fmaf(pk[k], q[u][k], h);
                        omh = fmaf(ok[k], q[u][k], omh);
                    }
                    h = fminf(fmaxf(h, EM_LO), EM_HI);
                    omh = fminf(fmaxf(omh, EM_LO), EM_HI);
                    // Branchless missing-genotype handling (g == 3 contributes nothing).
                    const bool obs = (g != 3u);
                    nobs[u] += obs;
                    const float gf = obs ? (float)g : 0.0f;
                    const float g2 = obs ? 2.0f - (float)g : 0.0f;
                    const float ca = gf * fast_rcp(h);
                    const float cb = g2 * fast_rcp(omh);
#pragma unroll
                    for (int k = 0; k < K; ++k) acc[u][k] = fmaf(ca, pk[k], fmaf(cb, ok[k], acc[u][k]));
                }
            }
        }
    }
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        if (!act[u]) continue;
        const int64_t n = nbase + (int64_t)u * blockDim.x;
#pragma unroll
        for (int k = 0; k < K; ++k) atomicAdd(&T[n * K + k], (double)acc[u][k]);
        if (cnt != nullptr) atomicAdd(&cnt[n], (double)nobs[u]);
    }
}

// Adam-EM A/B pass in the owner layout (see p_pass_own_kernel), with 2K accumulators
// summed in two levels (per tile, then across tiles).
template <int K>
__global__ void __launch_bounds__(128)
em_ab_own_kernel(const uint8_t* __restrict__ G, const double* __restrict__ P,
                 const float* __restrict__ Qt, int64_t N, int64_t m_start, int64_t m_count,
                 int tiles_per_chunk, double* __restrict__ Aout, double* __restrict__ Bout)
{
    constexpr int V = 2 * K;
    constexpr int KP = KPad<K>::value;
    __shared__ __align__(16) float qs[PO_TN * KP];
    __shared__ uint32_t gs[PO_RB * PO_GW];

    const int t = threadIdx.x;
    const int rl = t >> 2;
    const int shift = 2 * (t & 3);
    const int64_t n_rows_total = (m_count + 3) >> 2;
    const int64_t row0 = (int64_t)blockIdx.x * PO_RB;
    const int64_t m_local = (row0 + rl) * 4 + (t & 3);
    const bool valid = m_local < m_count;
    const int n_tiles = (int)((N + PO_TN - 1) / PO_TN);
    const int tile0 = blockIdx.y * tiles_per_chunk;
    const int tile1 = min(n_tiles, tile0 + tiles_per_chunk);

    float p[K], o[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const double pv = valid ? __ldg(&P[(m_start + m_local) * K + k]) : 0.5;
        p[k] = (float)pv;
        o[k] = (float)(1.0 - pv);
        pin_reg(p[k]);
        pin_reg(o[k]);
    }
    float acc_out[V];
#pragma unroll
    for (int v = 0; v < V; ++v) acc_out[v] = 0.0f;

    for (int tile = tile0; tile < tile1; ++tile) {
        const int64_t n0 = (int64_t)tile * PO_TN;
        const int tn = (int)min((int64_t)PO_TN, N - n0);
        __syncthreads();
        own_stage_tile<K>(G, Qt, N, n0, tn, row0, n_rows_total, qs, gs);
        __syncthreads();
        if (!valid) continue;

        float acc[V];
#pragma unroll
        for (int v = 0; v < V; ++v) acc[v] = 0.0f;
        const int nw = (tn + 3) >> 2;
        for (int w = 0; w < nw; ++w) {
            const uint32_t gw = gs[rl * PO_GW + w] >> shift;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float q[K];
                load_row<K>(qs + (4 * w + b) * KP, q);
                const uint32_t g = (gw >> (8 * b)) & 3u;
                float h = 0.0f, omh = 0.0f;
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    h = fmaf(p[k], q[k], h);
                    omh = fmaf(o[k], q[k], omh);
                }
                h = fminf(fmaxf(h, EM_LO), EM_HI);
                omh = fminf(fmaxf(omh, EM_LO), EM_HI);
                const bool obs = (g != 3u);
                const float gf = obs ? (float)g : 0.0f;
                const float g2 = obs ? 2.0f - (float)g : 0.0f;
                const float ca = gf * fast_rcp(h);
                const float cb = g2 * fast_rcp(omh);
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    acc[k] = fmaf(ca, q[k], acc[k]);
                    acc[K + k] = fmaf(cb, q[k], acc[K + k]);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < V; ++v) acc_out[v] += acc[v];
    }

    if (!valid) return;
    const bool add = gridDim.y > 1;
    const int64_t m = m_start + m_local;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (add) {
            atomicAdd(&Aout[m * K + k], (double)acc_out[k]);
            atomicAdd(&Bout[m * K + k], (double)acc_out[K + k]);
        } else {
            Aout[m * K + k] = (double)acc_out[k];
            Bout[m * K + k] = (double)acc_out[K + k];
        }
    }
}

// --------------------------------------------------------------------------------
// Randomized SVD passes on the centred genotypes x_mn = (g - 2 f_m) (0 if missing):
//   svd_xv : out[m, l]  = scale_m * sum_n x_mn V[n, l]        (V: N x L, row-major)
//   svd_xtu: out[n, l] += sum_m x_mn scale_m U[m, l]          (U: M x L, global rows)
// scale may be null (= 1). L is padded to a bucket; padded columns are zero.
// svd_xv uses a tiled SNP-block geometry (32 SNPs per block), svd_xtu the Q-pass geometry.
// --------------------------------------------------------------------------------
// svd_xv: a block owns 8 byte rows (32 SNPs), one warp per byte row. Each thread
// handles SP SNPs of its byte (SP = 4 for L <= 32, else 2) over individuals
// n = nl + stride * t, so every V value read from shared memory feeds SP FMAs.
// (Single-level float accumulation: this only feeds the randomized SVD init.)
template <int L>
__global__ void __launch_bounds__(256)
svd_xv_kernel(const uint8_t* __restrict__ G, const float* __restrict__ f,
              const float* __restrict__ scale, const float* __restrict__ V,
              int64_t N, int64_t m_start, int64_t m_count, float* __restrict__ out)
{
    constexpr int TN = 128;
    constexpr int ROWS = 8;
    constexpr int SP = (L <= 32) ? 4 : 2;     // SNPs per thread
    constexpr int GROUPS = 4 / SP;            // lane groups per warp
    constexpr int STRIDE = 32 / GROUPS;       // individuals stride within a group
    __shared__ float vs[L][TN];
    __shared__ uint8_t gs[ROWS][TN];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane / STRIDE;
    const int nl = lane % STRIDE;
    const int64_t n_rows_total = (m_count + 3) >> 2;
    const int64_t n_blocks_m = (n_rows_total + ROWS - 1) / ROWS;

    for (int64_t bm = blockIdx.x; bm < n_blocks_m; bm += gridDim.x) {
        const int64_t row0 = bm * ROWS;
        const int64_t row = row0 + warp;
        const bool row_ok = row < n_rows_total;
        float twof[SP];
        bool valid[SP];
#pragma unroll
        for (int s2 = 0; s2 < SP; ++s2) {
            const int64_t m_local = row * 4 + grp * SP + s2;
            valid[s2] = row_ok && m_local < m_count;
            twof[s2] = valid[s2] ? 2.0f * f[m_start + m_local] : 0.0f;
        }
        float acc[SP][L];
#pragma unroll
        for (int s2 = 0; s2 < SP; ++s2)
#pragma unroll
            for (int l = 0; l < L; ++l) acc[s2][l] = 0.0f;

        const int n_tiles = (int)((N + TN - 1) / TN);
        int tile = (int)(bm % n_tiles);
        for (int it = 0; it < n_tiles; ++it, tile = (tile + 1 == n_tiles) ? 0 : tile + 1) {
            const int64_t n0 = (int64_t)tile * TN;
            const int tn = (int)min((int64_t)TN, N - n0);
            __syncthreads();
            for (int idx = threadIdx.x; idx < L * TN; idx += blockDim.x) {
                const int j = idx / L, l = idx % L;
                vs[l][j] = (j < tn) ? __ldg(&V[(n0 + j) * L + l]) : 0.0f;
            }
            for (int idx = threadIdx.x; idx < ROWS * TN; idx += blockDim.x) {
                const int r = idx / TN, j = idx % TN;
                const int64_t gr = row0 + r;
                gs[r][j] = (j < tn && gr < n_rows_total) ? __ldg(&G[gr * N + n0 + j]) : (uint8_t)0xFF;
            }
            __syncthreads();
            if (!row_ok) continue;
#pragma unroll 2
            for (int j = nl; j < tn; j += STRIDE) {
                const uint32_t byte = (uint32_t)gs[warp][j];
                float x[SP];
#pragma unroll
                for (int s2 = 0; s2 < SP; ++s2) {
                    const uint32_t g = (byte >> (2 * (grp * SP + s2))) & 3u;
                    x[s2] = (g == 3u) ? 0.0f : ((float)g - twof[s2]);
                }
#pragma unroll
                for (int l = 0; l < L; ++l) {
                    const float v = vs[l][j];
#pragma unroll
                    for (int s2 = 0; s2 < SP; ++s2) acc[s2][l] = fmaf(x[s2], v, acc[s2][l]);
                }
            }
        }
        // Reduce over the STRIDE lanes of each group.
#pragma unroll
        for (int s2 = 0; s2 < SP; ++s2)
#pragma unroll
            for (int l = 0; l < L; ++l) {
                float r = acc[s2][l];
#pragma unroll
                for (int o = 1; o < STRIDE; o <<= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
                acc[s2][l] = r;
            }
#pragma unroll
        for (int s2 = 0; s2 < SP; ++s2) {
            if (!valid[s2]) continue;
            const int64_t m = m_start + row * 4 + grp * SP + s2;
            const float sc = scale ? scale[m] : 1.0f;
#pragma unroll
            for (int l = 0; l < L; ++l)
                if ((l % STRIDE) == nl) out[m * L + l] = sc * acc[s2][l];
        }
    }
}

template <int L, int TILE>
__global__ void __launch_bounds__(128)
svd_xtu_kernel(const uint8_t* __restrict__ G, const float* __restrict__ f,
               const float* __restrict__ scale, const float* __restrict__ U,
               int64_t N, int64_t m_start, int64_t m_count, int64_t snps_per_block,
               double* __restrict__ out)
{
    static_assert(L % 4 == 0, "L must be a multiple of 4");
    __shared__ __align__(16) float Us[TILE][L];
    __shared__ float Fs[TILE];

    const int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool act = n < N;
    const int64_t b0 = (int64_t)blockIdx.y * snps_per_block;
    const int64_t b1 = min(b0 + snps_per_block, m_count);

    float acc[L];
#pragma unroll
    for (int l = 0; l < L; ++l) acc[l] = 0.0f;

    for (int64_t t0 = b0; t0 < b1; t0 += TILE) {
        const int tl = (int)min((int64_t)TILE, b1 - t0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < tl * L; idx += blockDim.x) {
            const int i = idx / L, l = idx % L;
            const int64_t m = m_start + t0 + i;
            Us[i][l] = U[m * L + l] * (scale ? scale[m] : 1.0f);
        }
        for (int i = threadIdx.x; i < tl; i += blockDim.x) Fs[i] = 2.0f * f[m_start + t0 + i];
        __syncthreads();
        if (!act) continue;
        for (int i0 = 0; i0 < tl; i0 += 4) {
            const uint32_t byte = G[((t0 + i0) >> 2) * N + n];
            const int sub = min(4, tl - i0);
            for (int s2 = 0; s2 < sub; ++s2) {
                const int i = i0 + s2;
                const uint32_t g = (byte >> (2 * s2)) & 3u;
                const float x = (g == 3u) ? 0.0f : ((float)g - Fs[i]);
                const float4* u4 = reinterpret_cast<const float4*>(Us[i]);
#pragma unroll
                for (int c = 0; c < L / 4; ++c) {
                    const float4 v = u4[c];
                    acc[4 * c + 0] = fmaf(x, v.x, acc[4 * c + 0]);
                    acc[4 * c + 1] = fmaf(x, v.y, acc[4 * c + 1]);
                    acc[4 * c + 2] = fmaf(x, v.z, acc[4 * c + 2]);
                    acc[4 * c + 3] = fmaf(x, v.w, acc[4 * c + 3]);
                }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int l = 0; l < L; ++l) atomicAdd(&out[n * L + l], (double)acc[l]);
}

// Allele frequencies: f[m] = sum_n g / (2 * #observed). One warp per byte row
// (4 SNPs), integer counts, so the result is exact before the final division.
__global__ void __launch_bounds__(256)
freq_kernel(const uint8_t* __restrict__ G, int64_t N, int64_t m_start, int64_t m_count,
            float* __restrict__ f)
{
    const int lane = threadIdx.x & 31;
    const int64_t warp_global = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int64_t n_warps = ((int64_t)gridDim.x * blockDim.x) >> 5;
    const int64_t n_rows = (m_count + 3) >> 2;
    for (int64_t row = warp_global; row < n_rows; row += n_warps) {
        const uint8_t* grow = G + row * N;
        unsigned long long sums[4] = {0, 0, 0, 0};
        unsigned long long cnts[4] = {0, 0, 0, 0};
        for (int64_t n = lane; n < N; n += 32) {
            const uint32_t b = grow[n];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t g = (b >> (2 * s)) & 3u;
                const uint32_t obs = g != 3u;
                sums[s] += obs * g;
                cnts[s] += obs;
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sums[s] += __shfl_xor_sync(0xffffffffu, sums[s], o);
                cnts[s] += __shfl_xor_sync(0xffffffffu, cnts[s], o);
            }
        }
        if (lane < 4) {
            const int64_t m = row * 4 + lane;
            if (m < m_count) {
                const unsigned long long c = cnts[lane];
                f[m_start + m] = c > 0 ? (float)((double)sums[lane] / (2.0 * (double)c)) : 0.0f;
            }
        }
    }
}

int sm_count(const torch::Tensor& t) {
    int dev = t.get_device();
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms > 0 ? sms : 32;
}

// Pick a SNP range per block so the 2-D grid has enough blocks, bounded so the
// float32 per-thread partial sums stay short. Always a multiple of TILE (and 4).
int64_t pick_snps_per_block(int64_t bx, int64_t m_count, int sms, int tile) {
    const int64_t target_blocks = (int64_t)sms * 16;
    int64_t by = (target_blocks + bx - 1) / bx;
    if (by < 1) by = 1;
    int64_t spb = (m_count + by - 1) / by;
    const int64_t max_spb = 2048;
    const int64_t min_spb = 256;
    if (spb > max_spb) spb = max_spb;
    if (spb < min_spb) spb = min_spb;
    spb = ((spb + tile - 1) / tile) * tile;
    return spb;
}

int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : dflt;
}

void check_inputs(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
                  int64_t m_start, int64_t m_count, int64_t K) {
    TORCH_CHECK(G.is_cuda() && P.is_cuda() && Qt.is_cuda(), "fused kernels need CUDA tensors");
    TORCH_CHECK(G.scalar_type() == torch::kUInt8 && G.is_contiguous(), "G must be contiguous uint8");
    TORCH_CHECK(P.scalar_type() == torch::kFloat64 && P.is_contiguous(), "P must be contiguous float64");
    TORCH_CHECK(Qt.scalar_type() == torch::kFloat32 && Qt.is_contiguous(), "Qt must be contiguous float32 (K x N)");
    TORCH_CHECK(m_start % 4 == 0, "m_start must be a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= FK_MAX_K, "fused kernels support 1 <= K <= ", FK_MAX_K);
    TORCH_CHECK(P.size(1) == K && Qt.size(0) == K, "shape mismatch");
    TORCH_CHECK(G.size(0) * 4 >= m_count, "G has too few packed rows for m_count");
}

#define FK_DISPATCH_K(K, MACRO)                                         \
    switch (K) {                                                          \
        case 1: MACRO(1); break;  case 2: MACRO(2); break;                \
        case 3: MACRO(3); break;  case 4: MACRO(4); break;                \
        case 5: MACRO(5); break;  case 6: MACRO(6); break;                \
        case 7: MACRO(7); break;  case 8: MACRO(8); break;                \
        case 9: MACRO(9); break;  case 10: MACRO(10); break;              \
        case 11: MACRO(11); break; case 12: MACRO(12); break;             \
        case 13: MACRO(13); break; case 14: MACRO(14); break;             \
        case 15: MACRO(15); break; case 16: MACRO(16); break;             \
        default: TORCH_CHECK(false, "unsupported K");                     \
    }

constexpr int QTILE = 64;

}  // namespace

// G: packed rows for SNPs [m_start, m_start + m_count) with row 0 == SNP m_start.
// P: full (M x K) float64 (kernels index it by global SNP). Qt: (K x N) float32.
// Accumulates (+=) into XtX (N x K x K) and Xtz (N x K), float64.
void q_grad_hess(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
                 int64_t m_start, int64_t m_count, torch::Tensor XtX, torch::Tensor Xtz) {
    const int64_t K = P.size(1);
    check_inputs(G, P, Qt, m_start, m_count, K);
    const int64_t N = G.size(1);
    const int ni = env_int("ADAMIXTURE_QNI", K <= 6 ? 2 : 1);
    auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_Q_NI(KK, NN) do {                                                                        const int64_t bx = (N + 128 * NN - 1) / (128 * NN);                                              const int64_t spb = pick_snps_per_block(bx, m_count, sm_count(G), QTILE);                        dim3 grid((unsigned)bx, (unsigned)((m_count + spb - 1) / spb));                                  q_pass_kernel<KK, QTILE, NN><<<grid, 128, 0, stream>>>(                                              G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start,                   m_count, spb, XtX.data_ptr<double>(), Xtz.data_ptr<double>());                           } while (0)
#define LAUNCH_Q(KK) do { if (ni >= 2) LAUNCH_Q_NI(KK, 2); else LAUNCH_Q_NI(KK, 1); } while (0)
    FK_DISPATCH_K(K, LAUNCH_Q);
#undef LAUNCH_Q
#undef LAUNCH_Q_NI
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Grid for the owner-layout SNP passes: 128 SNPs per block along x; the individuals
// are split over y when there are fewer than ~8 SNP blocks per SM, in which case the
// outputs are accumulated atomically and the caller must zero the rows first.
struct OwnGrid { dim3 grid; int tiles_per_chunk; bool accumulate; };

OwnGrid own_grid(int64_t m_count, int64_t N, int sms) {
    const int64_t bx = ((m_count + 3) / 4 + PO_RB - 1) / PO_RB;
    const int64_t n_tiles = (N + PO_TN - 1) / PO_TN;
    int64_t ny = std::max<int64_t>(1, std::min<int64_t>(n_tiles, ((int64_t)sms * 8 + bx - 1) / bx));
    const int64_t tpc = (n_tiles + ny - 1) / ny;
    ny = (n_tiles + tpc - 1) / tpc;
    return {dim3((unsigned)bx, (unsigned)ny), (int)tpc, ny > 1};
}

// Writes XtX (M x K x K) / Xtz (M x K) rows [m_start, m_start + m_count).
void p_grad_hess(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
                 int64_t m_start, int64_t m_count, torch::Tensor XtX, torch::Tensor Xtz) {
    const int64_t K = P.size(1);
    check_inputs(G, P, Qt, m_start, m_count, K);
    const int64_t N = G.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    const OwnGrid og = own_grid(m_count, N, sm_count(G));
    if (og.accumulate) {
        XtX.narrow(0, m_start, m_count).zero_();
        Xtz.narrow(0, m_start, m_count).zero_();
    }
#define LAUNCH_P(KK) p_pass_own_kernel<KK><<<og.grid, 128, 0, stream>>>(                                  G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start,                   m_count, og.tiles_per_chunk, XtX.data_ptr<double>(), Xtz.data_ptr<double>())
    FK_DISPATCH_K(K, LAUNCH_P);
#undef LAUNCH_P
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Accumulates (+=) the log-likelihood into out (1-element float64 tensor).
void loglik(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
            int64_t m_start, int64_t m_count, torch::Tensor out) {
    const int64_t K = P.size(1);
    TORCH_CHECK(Qt.size(0) == 2 * K, "loglik expects Qt2 = [float(Q^T); float(Q^T - hi)] (2K x N)");
    check_inputs(G, P, Qt.narrow(0, 0, K).contiguous(), m_start, m_count, K);
    const int64_t N = G.size(1);
    const int ni = env_int("ADAMIXTURE_LNI", K <= 8 ? 4 : 2);
    auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_L_NI(KK, NN) do {                                                                        const int64_t bx = (N + 128 * NN - 1) / (128 * NN);                                              const int64_t spb = pick_snps_per_block(bx, m_count, sm_count(G), QTILE);                        dim3 grid((unsigned)bx, (unsigned)((m_count + spb - 1) / spb));                                  loglik_kernel<KK, QTILE, NN><<<grid, 128, 0, stream>>>(                                              G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start,                   m_count, spb, out.data_ptr<double>());                                                   } while (0)
#define LAUNCH_L(KK) do {                                                                               if (ni >= 4) LAUNCH_L_NI(KK, 4); else if (ni >= 2) LAUNCH_L_NI(KK, 2);                           else LAUNCH_L_NI(KK, 1);                                                                     } while (0)
    FK_DISPATCH_K(K, LAUNCH_L);
#undef LAUNCH_L
#undef LAUNCH_L_NI
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Adam-EM statistics. Writes A/B rows [m_start, m_start+m_count), accumulates T (N x K)
// and, if C is non-empty, the number of observed genotypes per individual (N).
void em_stats(const torch::Tensor& G, const torch::Tensor& P, const torch::Tensor& Qt,
              int64_t m_start, int64_t m_count, torch::Tensor Aout, torch::Tensor Bout,
              torch::Tensor T, torch::Tensor C) {
    const int64_t K = P.size(1);
    check_inputs(G, P, Qt, m_start, m_count, K);
    const int64_t N = G.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = sm_count(G);
    const OwnGrid og = own_grid(m_count, N, sms);
    if (og.accumulate) {
        Aout.narrow(0, m_start, m_count).zero_();
        Bout.narrow(0, m_start, m_count).zero_();
    }
    double* cptr = C.numel() > 0 ? C.data_ptr<double>() : nullptr;
    const int ni = env_int("ADAMIXTURE_ENI", K <= 8 ? 2 : 1);
#define LAUNCH_ET(KK, NN) do {                                                                  \
        const int64_t bx = (N + 128 * NN - 1) / (128 * NN);                                      \
        const int64_t spb = pick_snps_per_block(bx, m_count, sms, QTILE);                        \
        dim3 grid((unsigned)bx, (unsigned)((m_count + spb - 1) / spb));                          \
        em_t_kernel<KK, QTILE, NN><<<grid, 128, 0, stream>>>(                                    \
            G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start,       \
            m_count, spb, T.data_ptr<double>(), cptr);                                           \
    } while (0)
#define LAUNCH_E(KK) do {                                                                       \
        em_ab_own_kernel<KK><<<og.grid, 128, 0, stream>>>(                                       \
            G.data_ptr<uint8_t>(), P.data_ptr<double>(), Qt.data_ptr<float>(), N, m_start,       \
            m_count, og.tiles_per_chunk, Aout.data_ptr<double>(), Bout.data_ptr<double>());      \
        if (ni >= 2) LAUNCH_ET(KK, 2); else LAUNCH_ET(KK, 1);                                    \
    } while (0)
    FK_DISPATCH_K(K, LAUNCH_E);
#undef LAUNCH_E
#undef LAUNCH_ET
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define FK_DISPATCH_L(L, MACRO)                                         \
    switch (L) {                                                          \
        case 20: MACRO(20); break; case 24: MACRO(24); break;             \
        case 28: MACRO(28); break; case 32: MACRO(32); break;             \
        case 40: MACRO(40); break; case 48: MACRO(48); break;             \
        case 64: MACRO(64); break;                                        \
        default: TORCH_CHECK(false, "unsupported padded SVD rank ", L);   \
    }

void check_svd(const torch::Tensor& G, const torch::Tensor& f, const torch::Tensor& scale,
               const torch::Tensor& X, int64_t m_start) {
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kUInt8 && G.is_contiguous(), "G must be contiguous CUDA uint8");
    TORCH_CHECK(f.is_cuda() && f.scalar_type() == torch::kFloat32 && f.is_contiguous(), "f must be contiguous CUDA float32");
    TORCH_CHECK(scale.numel() == 0 || (scale.is_cuda() && scale.scalar_type() == torch::kFloat32 && scale.is_contiguous()),
                "scale must be empty or contiguous CUDA float32");
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kFloat32 && X.is_contiguous(), "factor must be contiguous CUDA float32");
    TORCH_CHECK(m_start % 4 == 0, "m_start must be a multiple of 4");
}

// out (M x L float32): rows [m_start, m_start + m_count) = scale * X_chunk @ V.
void svd_xv(const torch::Tensor& G, const torch::Tensor& f, const torch::Tensor& scale,
            const torch::Tensor& V, int64_t m_start, int64_t m_count, torch::Tensor out) {
    check_svd(G, f, scale, V, m_start);
    const int64_t N = G.size(1);
    const int64_t L = V.size(1);
    TORCH_CHECK(V.size(0) == N && out.size(1) == L, "svd_xv shape mismatch");
    const float* sp = scale.numel() ? scale.data_ptr<float>() : nullptr;
    const int64_t n_rows = (m_count + 3) / 4;
    const unsigned blocks = (unsigned)std::max<int64_t>(1, std::min<int64_t>((n_rows + 7) / 8, (int64_t)sm_count(G) * 64));
    auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_XV(LL) svd_xv_kernel<LL><<<blocks, 256, 0, stream>>>(                                  \
        G.data_ptr<uint8_t>(), f.data_ptr<float>(), sp, V.data_ptr<float>(), N, m_start, m_count,  \
        out.data_ptr<float>())
    FK_DISPATCH_L(L, LAUNCH_XV);
#undef LAUNCH_XV
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out (N x L float64) += X_chunk^T @ (scale * U[m_start : m_start + m_count]).
void svd_xtu(const torch::Tensor& G, const torch::Tensor& f, const torch::Tensor& scale,
             const torch::Tensor& U, int64_t m_start, int64_t m_count, torch::Tensor out) {
    check_svd(G, f, scale, U, m_start);
    const int64_t N = G.size(1);
    const int64_t L = U.size(1);
    TORCH_CHECK(out.scalar_type() == torch::kFloat64 && out.size(0) == N && out.size(1) == L, "svd_xtu shape mismatch");
    const float* sp = scale.numel() ? scale.data_ptr<float>() : nullptr;
    const int64_t bx = (N + 127) / 128;
    const int64_t spb = pick_snps_per_block(bx, m_count, sm_count(G), QTILE);
    dim3 grid((unsigned)bx, (unsigned)((m_count + spb - 1) / spb));
    auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_XTU(LL) svd_xtu_kernel<LL, QTILE><<<grid, 128, 0, stream>>>(                           \
        G.data_ptr<uint8_t>(), f.data_ptr<float>(), sp, U.data_ptr<float>(), N, m_start, m_count, \
        spb, out.data_ptr<double>())
    FK_DISPATCH_L(L, LAUNCH_XTU);
#undef LAUNCH_XTU
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Writes f[m_start : m_start + m_count] (float32) from packed rows G.
void freq(const torch::Tensor& G, int64_t m_start, int64_t m_count, torch::Tensor f) {
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kUInt8 && G.is_contiguous(), "G must be contiguous CUDA uint8");
    TORCH_CHECK(f.is_cuda() && f.scalar_type() == torch::kFloat32, "f must be CUDA float32");
    TORCH_CHECK(m_start % 4 == 0, "m_start must be a multiple of 4");
    const int64_t N = G.size(1);
    const int64_t n_rows = (m_count + 3) / 4;
    const unsigned blocks = (unsigned)std::min<int64_t>((n_rows + 7) / 8, (int64_t)sm_count(G) * 32);
    freq_kernel<<<std::max(1u, blocks), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        G.data_ptr<uint8_t>(), N, m_start, m_count, f.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(fused_kernel, m) {
    m.def("freq(Tensor G, int m_start, int m_count, Tensor(a!) f) -> ()");
    m.def("svd_xv(Tensor G, Tensor f, Tensor scale, Tensor V, int m_start, int m_count, Tensor(a!) out) -> ()");
    m.def("svd_xtu(Tensor G, Tensor f, Tensor scale, Tensor U, int m_start, int m_count, Tensor(a!) out) -> ()");
    m.def("q_grad_hess(Tensor G, Tensor P, Tensor Qt, int m_start, int m_count, Tensor(a!) XtX, Tensor(b!) Xtz) -> ()");
    m.def("p_grad_hess(Tensor G, Tensor P, Tensor Qt, int m_start, int m_count, Tensor(a!) XtX, Tensor(b!) Xtz) -> ()");
    m.def("loglik(Tensor G, Tensor P, Tensor Qt, int m_start, int m_count, Tensor(a!) out) -> ()");
    m.def("em_stats(Tensor G, Tensor P, Tensor Qt, int m_start, int m_count, Tensor(a!) A, Tensor(b!) B, Tensor(c!) T, Tensor(d!) C) -> ()");
}

TORCH_LIBRARY_IMPL(fused_kernel, CUDA, m) {
    m.impl("freq", TORCH_FN(freq));
    m.impl("svd_xv", TORCH_FN(svd_xv));
    m.impl("svd_xtu", TORCH_FN(svd_xtu));
    m.impl("q_grad_hess", TORCH_FN(q_grad_hess));
    m.impl("p_grad_hess", TORCH_FN(p_grad_hess));
    m.impl("loglik", TORCH_FN(loglik));
    m.impl("em_stats", TORCH_FN(em_stats));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
