#include <mma.h>
#include "fa_common.h"
// ============================================================================
// CUDA wmma FlashAttention-2 ablation baseline (v2):
// Computes QK^T and P*V via nvcuda::wmma while performing row-wise online
// softmax in shared memory. Because wmma accumulator fragment lane-to-element
// mapping is opaque to user code, S must be stored to SMEM and O must stay in
// SMEM for row-wise alpha rescaling, introducing 5 __syncthreads() per tile.
// Measured on RTX 4090 (S=4096, D=128): 24.4 TFLOPS (v4 with cp.async reaches
// 34.8 TFLOPS = 28% of Triton FA2), directly quantifying the wmma layout tax.
// ============================================================================
using namespace nvcuda;
constexpr int BM = 64, BN = 64, WARPS = 4;

// Dynamic SMEM layout (16B-aligned offsets, total 92,928 B = 90.75 KB):
//   Osm: float[64][128] (32,768 B)   Ssm: float[64][68] (17,408 B, +4 bank pad)
//   m/l/a: float[64]*3  (   768 B)   Ks/Vs: half[64][128] (16,384 B each)
//   Psm: half[64][72]   ( 9,216 B, +8 half bank pad)
constexpr int OFF_O = 0;                       // float [64][128] 32768
constexpr int OFF_S = 32768;                   // float [64][68]  17408
constexpr int OFF_ML = 50176;                  // float m[64] l[64] a[64] 768
constexpr int OFF_K = 50944;                   // half  [64][128] 16384
constexpr int OFF_V = 67328;                   // half  [64][128] 16384
constexpr int OFF_P = 83712;                   // half  [64][72]   9216
constexpr int SMEM_BYTES = 92928;
constexpr int LDS = 68, LDP = 72;

__global__ void fa2_v2_kernel(const half* Q, const half* K, const half* V,
                              half* O, int Hq, int Hkv, int S, bool causal) {
    extern __shared__ char smem[];
    float* Osm = (float*)(smem + OFF_O);
    float* Ssm = (float*)(smem + OFF_S);
    float* m_s = (float*)(smem + OFF_ML);
    float* l_s = m_s + BM;
    float* a_s = l_s + BM;
    half* Ks = (half*)(smem + OFF_K);
    half* Vs = (half*)(smem + OFF_V);
    half* Psm = (half*)(smem + OFF_P);

    const int tid = threadIdx.x, warp = tid / 32;
    const int h = blockIdx.y, b = blockIdx.z;
    const int kvh = h / (Hq / Hkv);            // GQA head mapping
    const int q0 = blockIdx.x * BM;            // query row base for this CTA
    const half* k = K + (size_t)(b * Hkv + kvh) * S * FA_D;
    const half* v = V + (size_t)(b * Hkv + kvh) * S * FA_D;
    const half* q = Q + ((size_t)(b * Hq + h) * S + q0) * FA_D;

    // Initialize O accumulator and online softmax state (m = -inf sentinel, l = 0).
    for (int i = tid; i < BM * FA_D; i += blockDim.x) Osm[i] = 0.f;
    if (tid < BM) { m_s[tid] = -1e30f; l_s[tid] = 0.f; }

    // Load Q fragments once into registers across D=128 (8 x 16-elem tiles).
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk)
        wmma::load_matrix_sync(af[kk], q + (warp * 16) * FA_D + kk * 16, FA_D);

    const float scale = rsqrtf((float)FA_D);
    // Uniform causal tile limit so all threads execute identical barrier counts.
    const int nlimit = causal ? min(q0 + BM, S) : S;

    for (int n0 = 0; n0 < nlimit; n0 += BN) {
        __syncthreads();   // WAR guard before overwriting Ks/Vs
        // Stage 1: cooperative float4 load of K/V tiles (assumes S % 64 == 0).
        for (int t = tid; t < BN * FA_D / 8; t += blockDim.x) {
            int r = (t * 8) / FA_D, c = (t * 8) % FA_D;
            *(float4*)&Ks[r * FA_D + c] = *(const float4*)&k[(size_t)(n0 + r) * FA_D + c];
            *(float4*)&Vs[r * FA_D + c] = *(const float4*)&v[(size_t)(n0 + r) * FA_D + c];
        }
        __syncthreads();   // RAW guard: K/V tiles visible to all warps
        #pragma unroll
        for (int n = 0; n < 4; ++n) {                  // Stage 2: QK^T via wmma
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
            wmma::fill_fragment(sc, 0.f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half,
                               wmma::col_major> bf;    // col_major view gives K^T
                wmma::load_matrix_sync(bf, &Ks[(n * 16) * FA_D + kk * 16], FA_D);
                wmma::mma_sync(sc, af[kk], bf, sc);
            }
            // Architecture tax: opaque wmma layout forces storing S back to SMEM.
            wmma::store_matrix_sync(&Ssm[(warp * 16) * LDS + n * 16], sc,
                                    LDS, wmma::mem_row_major);
        }
        __syncthreads();   // RAW guard: Ssm visible to scalar softmax threads
        if (tid < BM) {                                // Stage 3: scalar row-wise softmax
            const int row = q0 + tid;
            const int jend = min(BN, (causal ? row + 1 : S) - n0);
            float rmax = -1e30f;
            for (int j = 0; j < jend; ++j)
                rmax = fmaxf(rmax, Ssm[tid * LDS + j] * scale);
            const float mn = fmaxf(m_s[tid], rmax);
            const float alpha = __expf(m_s[tid] - mn);
            float sum = 0.f;
            for (int j = 0; j < BN; ++j) {
                // Zero-fill masked/causal columns for dense 64-col wmma PV product.
                float p = j < jend ? __expf(Ssm[tid * LDS + j] * scale - mn) : 0.f;
                Psm[tid * LDP + j] = __float2half(p);
                sum += p;
            }
            l_s[tid] = l_s[tid] * alpha + sum;
            m_s[tid] = mn; a_s[tid] = alpha;
        }
        __syncthreads();   // RAW guard: Psm and alpha visible across warps
        for (int i = tid; i < BM * FA_D; i += blockDim.x)   // Stage 4: O *= alpha
            Osm[i] *= a_s[i / FA_D];
        __syncthreads();   // RAW guard: rescaled Osm visible to PV warps
        #pragma unroll
        for (int c = 0; c < 8; ++c) {                  // Stage 5: P * V accumulate
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv, oacc;
            wmma::fill_fragment(pv, 0.f);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half,
                               wmma::row_major> pf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half,
                               wmma::row_major> vf;
                wmma::load_matrix_sync(pf, &Psm[(warp * 16) * LDP + kk * 16], LDP);
                wmma::load_matrix_sync(vf, &Vs[(kk * 16) * FA_D + c * 16], FA_D);
                wmma::mma_sync(pv, pf, vf, pv);
            }
            float* optr = &Osm[(warp * 16) * FA_D + c * 16];
            wmma::load_matrix_sync(oacc, optr, FA_D, wmma::mem_row_major);
            #pragma unroll
            for (int e = 0; e < pv.num_elements; ++e) pv.x[e] += oacc.x[e];
            wmma::store_matrix_sync(optr, pv, FA_D, wmma::mem_row_major);
        }
    }
    __syncthreads();   // Final RAW guard before epilogue writeback
    half* o = O + ((size_t)(b * Hq + h) * S + q0) * FA_D;
    for (int i = tid; i < BM * FA_D; i += blockDim.x)
        o[i] = __float2half(Osm[i] / l_s[i / FA_D]);
}

void fa2_v2(const half* Q, const half* K, const half* V, half* O,
            int B, int Hq, int Hkv, int S, bool causal) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fa2_v2_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SMEM_BYTES);
        configured = true;
    }
    fa2_v2_kernel<<<dim3(S / BM, Hq, B), WARPS * 32, SMEM_BYTES>>>(
        Q, K, V, O, Hq, Hkv, S, causal);
}
