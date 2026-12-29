#include "sci_lg_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <malloc.h>

namespace scilg {

// ============================================================================
// ScratchArena
// ============================================================================
void ScratchArena::reset() noexcept {
    for (auto* block : retired) _aligned_free(block);
    retired.clear();
    off = 0;
}

ScratchArena::~ScratchArena() {
    reset();
    if (ptr) {
        _aligned_free(ptr);
        ptr = nullptr;
        cap = 0;
        off = 0;
    }
}

void ScratchArena::reserve(size_t bytes) {
    if (bytes <= cap) return;
    size_t new_cap = (bytes + 4095) & ~size_t(4095);
    uint8_t* p = static_cast<uint8_t*>(_aligned_malloc(new_cap, 64));
    if (!p) std::abort();
    if (ptr) {
        // Callers use the raw addresses, so copying bytes cannot move their views.
        if (off > 0) retired.push_back(ptr);
        else _aligned_free(ptr);
    }
    ptr = p;
    cap = new_cap;
}

void ScratchArena::grow(size_t min_cap) {
    size_t new_cap = std::max(min_cap, cap ? cap * 2 : size_t(16) * 1024 * 1024);
    reserve(new_cap);
}

// ============================================================================
// Weight Packing
// ============================================================================
void pack_linear_fp32(PackedLinearFP32& dst, const float* W, const float* b, int32_t N, int32_t K) {
    dst.N = N;
    dst.K = K;
    dst.W_raw = W;
    dst.b = b;
    // Pack into column blocks of NR=32, tail NR=16 or exact remainder
    size_t total = 0;
    for (int32_t j = 0; j < N; ) {
        int32_t nr = (N - j >= 32) ? 32 : ((N - j >= 16) ? 16 : (N - j));
        total += size_t(K) * size_t(nr);
        j += nr;
    }
    dst.W_packed.assign(total, 0.0f);
    float* p = dst.W_packed.data();
    for (int32_t j = 0; j < N; ) {
        int32_t nr = (N - j >= 32) ? 32 : ((N - j >= 16) ? 16 : (N - j));
        for (int32_t k = 0; k < K; ++k) {
            for (int32_t r = 0; r < nr; ++r) {
                p[k * nr + r] = W[(j + r) * K + k];
            }
        }
        p += size_t(K) * size_t(nr);
        j += nr;
    }
}

void pack_linear_int8(PackedLinearINT8& dst, const float* W, const float* b, int32_t N, int32_t K) {
    dst.N = N;
    dst.K = K;
    dst.K_pad = (K + 3) & ~3;
    dst.b = b;
    dst.scale_w.assign(N, 0.0f);
    dst.w_col_sum.assign(N, 0);

    std::vector<int8_t> wq(size_t(N) * size_t(dst.K_pad), 0);
    for (int32_t n = 0; n < N; ++n) {
        const float* row = W + size_t(n) * K;
        float max_abs = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float a = std::fabs(row[k]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        dst.scale_w[n] = scale;
        int32_t s = 0;
        int8_t* qrow = wq.data() + size_t(n) * dst.K_pad;
        for (int32_t k = 0; k < K; ++k) {
            int32_t q = static_cast<int32_t>(std::lrintf(row[k] * inv));
            q = std::clamp(q, -127, 127);
            qrow[k] = static_cast<int8_t>(q);
            s += q;
        }
        dst.w_col_sum[n] = s;
    }

    // Pack into NR=16 blocks, [n_blk][K_pad/4][16][4] for _mm512_dpbusd_epi32
    int32_t n_blocks = (N + 15) / 16;
    int32_t k4 = dst.K_pad / 4;
    dst.W_packed.assign(size_t(n_blocks) * size_t(k4) * 16 * 4, 0);
    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        int32_t j0 = nb * 16;
        int32_t nr = std::min(16, N - j0);
        int8_t* blk = dst.W_packed.data() + size_t(nb) * size_t(k4) * 64;
        for (int32_t kb = 0; kb < k4; ++kb) {
            int32_t k0 = kb * 4;
            int8_t* dst_g = blk + size_t(kb) * 64;
            for (int32_t r = 0; r < nr; ++r) {
                const int8_t* src = wq.data() + size_t(j0 + r) * dst.K_pad + k0;
                dst_g[r * 4 + 0] = src[0];
                dst_g[r * 4 + 1] = src[1];
                dst_g[r * 4 + 2] = src[2];
                dst_g[r * 4 + 3] = src[3];
            }
        }
    }
}

// ============================================================================
// Zen 4 AVX-512 FP32 GEMM: C(M, N) = A(M, K) @ W_packed(K, N)
// ============================================================================
static inline void micro_fp32_6x32(
    const float* A, int32_t lda,
    const float* Bp, int32_t K,
    float* C, int32_t ldc
) noexcept {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();

    const float* a0 = A;
    const float* a1 = A + lda;
    const float* a2 = A + 2 * lda;
    const float* a3 = A + 3 * lda;
    const float* a4 = A + 4 * lda;
    const float* a5 = A + 5 * lda;

    for (int32_t k = 0; k < K; ++k) {
        __m512 b0 = _mm512_loadu_ps(Bp);
        __m512 b1 = _mm512_loadu_ps(Bp + 16);
        Bp += 32;

        __m512 v;
        v = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(v, b0, c00); c01 = _mm512_fmadd_ps(v, b1, c01);
        v = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(v, b0, c10); c11 = _mm512_fmadd_ps(v, b1, c11);
        v = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(v, b0, c20); c21 = _mm512_fmadd_ps(v, b1, c21);
        v = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(v, b0, c30); c31 = _mm512_fmadd_ps(v, b1, c31);
        v = _mm512_set1_ps(a4[k]); c40 = _mm512_fmadd_ps(v, b0, c40); c41 = _mm512_fmadd_ps(v, b1, c41);
        v = _mm512_set1_ps(a5[k]); c50 = _mm512_fmadd_ps(v, b0, c50); c51 = _mm512_fmadd_ps(v, b1, c51);
    }

    _mm512_storeu_ps(C + 0 * ldc,      c00); _mm512_storeu_ps(C + 0 * ldc + 16, c01);
    _mm512_storeu_ps(C + 1 * ldc,      c10); _mm512_storeu_ps(C + 1 * ldc + 16, c11);
    _mm512_storeu_ps(C + 2 * ldc,      c20); _mm512_storeu_ps(C + 2 * ldc + 16, c21);
    _mm512_storeu_ps(C + 3 * ldc,      c30); _mm512_storeu_ps(C + 3 * ldc + 16, c31);
    _mm512_storeu_ps(C + 4 * ldc,      c40); _mm512_storeu_ps(C + 4 * ldc + 16, c41);
    _mm512_storeu_ps(C + 5 * ldc,      c50); _mm512_storeu_ps(C + 5 * ldc + 16, c51);
}

static inline void micro_fp32_mx32(
    int32_t mr, const float* A, int32_t lda,
    const float* Bp, int32_t K,
    float* C, int32_t ldc
) noexcept {
    __m512 c0[6], c1[6];
    for (int i = 0; i < mr; ++i) { c0[i] = _mm512_setzero_ps(); c1[i] = _mm512_setzero_ps(); }
    for (int32_t k = 0; k < K; ++k) {
        __m512 b0 = _mm512_loadu_ps(Bp);
        __m512 b1 = _mm512_loadu_ps(Bp + 16);
        Bp += 32;
        for (int i = 0; i < mr; ++i) {
            __m512 v = _mm512_set1_ps(A[i * lda + k]);
            c0[i] = _mm512_fmadd_ps(v, b0, c0[i]);
            c1[i] = _mm512_fmadd_ps(v, b1, c1[i]);
        }
    }
    for (int i = 0; i < mr; ++i) {
        _mm512_storeu_ps(C + i * ldc, c0[i]);
        _mm512_storeu_ps(C + i * ldc + 16, c1[i]);
    }
}

static inline void micro_fp32_mx16(
    int32_t mr, const float* A, int32_t lda,
    const float* Bp, int32_t K,
    float* C, int32_t ldc
) noexcept {
    __m512 c0[6];
    for (int i = 0; i < mr; ++i) c0[i] = _mm512_setzero_ps();
    for (int32_t k = 0; k < K; ++k) {
        __m512 b0 = _mm512_loadu_ps(Bp);
        Bp += 16;
        for (int i = 0; i < mr; ++i) {
            c0[i] = _mm512_fmadd_ps(_mm512_set1_ps(A[i * lda + k]), b0, c0[i]);
        }
    }
    for (int i = 0; i < mr; ++i) _mm512_storeu_ps(C + i * ldc, c0[i]);
}

void gemm_fp32_packed(const float* A, int32_t M, const PackedLinearFP32& W, float* C) {
    if (M <= 0 || W.N <= 0) return;
    const int32_t N = W.N;
    const int32_t K = W.K;
    const float* Bp = W.W_packed.data();

    for (int32_t j = 0; j < N; ) {
        int32_t nr = (N - j >= 32) ? 32 : ((N - j >= 16) ? 16 : (N - j));
        if (nr == 32) {
            int32_t i = 0;
            for (; i + 6 <= M; i += 6) {
                micro_fp32_6x32(A + size_t(i) * K, K, Bp, K, C + size_t(i) * N + j, N);
            }
            if (i < M) {
                micro_fp32_mx32(M - i, A + size_t(i) * K, K, Bp, K, C + size_t(i) * N + j, N);
            }
        } else if (nr == 16) {
            for (int32_t i = 0; i < M; i += 6) {
                int32_t mr = std::min(6, M - i);
                micro_fp32_mx16(mr, A + size_t(i) * K, K, Bp, K, C + size_t(i) * N + j, N);
            }
        } else {
            for (int32_t i = 0; i < M; ++i) {
                const float* ar = A + size_t(i) * K;
                for (int32_t r = 0; r < nr; ++r) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < K; ++k) sum += ar[k] * Bp[k * nr + r];
                    C[size_t(i) * N + j + r] = sum;
                }
            }
        }
        Bp += size_t(K) * size_t(nr);
        j += nr;
    }
}

// ============================================================================
// Zen 4 AVX-512 VNNI INT8 GEMM: dynamic per-row uint8 activation x per-channel int8 weight
// ============================================================================
static inline void quantize_rows_u8(
    const float* A, int32_t M, int32_t K, int32_t K_pad,
    uint8_t* Aq, float* scales, float* mins
) noexcept {
    for (int32_t m = 0; m < M; ++m) {
        const float* row = A + size_t(m) * K;
        __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::max());
        __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::max());
        int32_t k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_loadu_ps(row + k);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
        }
        float rmin = _mm512_reduce_min_ps(vmin);
        float rmax = _mm512_reduce_max_ps(vmax);
        for (; k < K; ++k) {
            rmin = std::min(rmin, row[k]);
            rmax = std::max(rmax, row[k]);
        }
        float range = rmax - rmin;
        float scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
        float inv = 1.0f / scale;
        scales[m] = scale;
        mins[m] = rmin;

        uint8_t* qrow = Aq + size_t(m) * K_pad;
        __m512 v_min = _mm512_set1_ps(rmin);
        __m512 v_inv = _mm512_set1_ps(inv);
        __m512 v_0 = _mm512_setzero_ps();
        __m512 v_255 = _mm512_set1_ps(255.0f);
        k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 x = _mm512_loadu_ps(row + k);
            __m512 qf = _mm512_mul_ps(_mm512_sub_ps(x, v_min), v_inv);
            qf = _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(qf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), v_0), v_255);
            __m512i qi = _mm512_cvtps_epi32(qf);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qrow + k), _mm512_cvtusepi32_epi8(qi));
        }
        for (; k < K; ++k) {
            int32_t q = static_cast<int32_t>(std::lrintf((row[k] - rmin) * inv));
            qrow[k] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        }
        for (; k < K_pad; ++k) qrow[k] = 0;
    }
}

void gemm_int8_vnni_packed(const float* A, int32_t M, const PackedLinearINT8& W, float* C, ScratchArena& arena) {
    if (M <= 0 || W.N <= 0) return;
    size_t mark = arena.save();
    const int32_t N = W.N;
    const int32_t K = W.K;
    const int32_t K_pad = W.K_pad;
    const int32_t k4 = K_pad / 4;

    uint8_t* Aq = arena.alloc<uint8_t>(size_t(M) * K_pad);
    float* scales = arena.alloc<float>(M);
    float* mins = arena.alloc<float>(M);
    quantize_rows_u8(A, M, K, K_pad, Aq, scales, mins);

    const int32_t n_blocks = (N + 15) / 16;
    const int8_t* Wp = W.W_packed.data();
    const float* sw = W.scale_w.data();
    const int32_t* wsum = W.w_col_sum.data();

    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        const int32_t j = nb * 16;
        const int32_t nr = std::min(16, N - j);
        const int8_t* blk = Wp + size_t(nb) * size_t(k4) * 64;
        __m512 v_sw = (nr == 16) ? _mm512_loadu_ps(sw + j) : _mm512_maskz_loadu_ps(__mmask16((1u << nr) - 1), sw + j);
        __m512 v_wsum = _mm512_cvtepi32_ps(
            (nr == 16) ? _mm512_loadu_si512(wsum + j) : _mm512_maskz_loadu_epi32(__mmask16((1u << nr) - 1), wsum + j)
        );
        __mmask16 mask = (nr == 16) ? __mmask16(0xFFFF) : __mmask16((1u << nr) - 1);

        int32_t i = 0;
        for (; i + 4 <= M; i += 4) {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(Aq + size_t(i + 0) * K_pad);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(Aq + size_t(i + 1) * K_pad);
            const uint32_t* a2 = reinterpret_cast<const uint32_t*>(Aq + size_t(i + 2) * K_pad);
            const uint32_t* a3 = reinterpret_cast<const uint32_t*>(Aq + size_t(i + 3) * K_pad);
            const int8_t* wptr = blk;
            for (int32_t kb = 0; kb < k4; ++kb) {
                __m512i wv = _mm512_loadu_si512(wptr);
                wptr += 64;
                acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32(static_cast<int32_t>(a0[kb])), wv);
                acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32(static_cast<int32_t>(a1[kb])), wv);
                acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32(static_cast<int32_t>(a2[kb])), wv);
                acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32(static_cast<int32_t>(a3[kb])), wv);
            }
            auto store_row = [&](int32_t r, __m512i acc) {
                __m512 fs = _mm512_set1_ps(scales[i + r]);
                __m512 fm = _mm512_set1_ps(mins[i + r]);
                __m512 y = _mm512_mul_ps(v_sw, _mm512_fmadd_ps(fs, _mm512_cvtepi32_ps(acc), _mm512_mul_ps(fm, v_wsum)));
                if (nr == 16) _mm512_storeu_ps(C + size_t(i + r) * N + j, y);
                else _mm512_mask_storeu_ps(C + size_t(i + r) * N + j, mask, y);
            };
            store_row(0, acc0); store_row(1, acc1); store_row(2, acc2); store_row(3, acc3);
        }
        for (; i < M; ++i) {
            __m512i acc = _mm512_setzero_si512();
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(Aq + size_t(i) * K_pad);
            const int8_t* wptr = blk;
            for (int32_t kb = 0; kb < k4; ++kb) {
                __m512i wv = _mm512_loadu_si512(wptr);
                wptr += 64;
                acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(static_cast<int32_t>(a0[kb])), wv);
            }
            __m512 y = _mm512_mul_ps(v_sw, _mm512_fmadd_ps(_mm512_set1_ps(scales[i]), _mm512_cvtepi32_ps(acc),
                                                             _mm512_mul_ps(_mm512_set1_ps(mins[i]), v_wsum)));
            if (nr == 16) _mm512_storeu_ps(C + size_t(i) * N + j, y);
            else _mm512_mask_storeu_ps(C + size_t(i) * N + j, mask, y);
        }
    }
    arena.restore(mark);
}

// ============================================================================
// Fused Maxout(nP=3) + bias + optional residual + LayerNorm(width=96, eps=1e-8)
// ============================================================================
void maxout3_ln_96(const float* in288, const float* bias288, const float* ln_g96, const float* ln_b96,
                   const float* residual96, float* out96, int32_t M) {
    alignas(64) float tmp[96];
    for (int32_t m = 0; m < M; ++m) {
        const float* x = in288 + size_t(m) * 288;
        float sum = 0.0f;
        for (int32_t o = 0; o < 96; ++o) {
            float v0 = x[o * 3 + 0] + bias288[o * 3 + 0];
            float v1 = x[o * 3 + 1] + bias288[o * 3 + 1];
            float v2 = x[o * 3 + 2] + bias288[o * 3 + 2];
            float best = v0;
            if (v1 > best) best = v1;
            if (v2 > best) best = v2;
            tmp[o] = best;
            sum += best;
        }
        float mu = sum * (1.0f / 96.0f);
        float var = 0.0f;
        __m512 vmu = _mm512_set1_ps(mu);
        __m512 vvar = _mm512_setzero_ps();
        for (int32_t o = 0; o < 96; o += 16) {
            __m512 d = _mm512_sub_ps(_mm512_load_ps(tmp + o), vmu);
            vvar = _mm512_fmadd_ps(d, d, vvar);
        }
        var = _mm512_reduce_add_ps(vvar) * (1.0f / 96.0f);
        float inv_std = 1.0f / std::sqrt(var + 1e-8f);
        __m512 vis = _mm512_set1_ps(inv_std);
        float* dst = out96 + size_t(m) * 96;
        if (residual96) {
            const float* res = residual96 + size_t(m) * 96;
            for (int32_t o = 0; o < 96; o += 16) {
                __m512 xhat = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(tmp + o), vmu), vis);
                __m512 y = _mm512_fmadd_ps(xhat, _mm512_loadu_ps(ln_g96 + o), _mm512_loadu_ps(ln_b96 + o));
                y = _mm512_add_ps(y, _mm512_loadu_ps(res + o));
                _mm512_storeu_ps(dst + o, y);
            }
        } else {
            for (int32_t o = 0; o < 96; o += 16) {
                __m512 xhat = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(tmp + o), vmu), vis);
                __m512 y = _mm512_fmadd_ps(xhat, _mm512_loadu_ps(ln_g96 + o), _mm512_loadu_ps(ln_b96 + o));
                _mm512_storeu_ps(dst + o, y);
            }
        }
    }
}

// ============================================================================
// Full Tok2Vec (exact pad=4 semantics per doc)
// ============================================================================
void run_tok2vec_doc(
    const ModelData&      model,
    const Tok2VecWeights& w,
    bool                  use_int8,
    int32_t               L,
    const uint64_t*       feats6,
    const int32_t*        row_ids,
    float*                out_tokvecs,
    ScratchArena&         arena
) {
    if (L <= 0) return;
    size_t mark = arena.save();
    const int32_t n_in = (w.n_tables + 1) * 96; // 672 (main) or 480 (ner)

    // 1. MultiHashEmbed + StaticVectors gather (fused zero-GEMM fast path when pre-projected INT8)
    const bool use_proj_i8 = (w.static_proj_q != nullptr && w.static_proj_s != nullptr);
    const int32_t sv_off = w.n_tables * 96;
    float* embed_in = arena.alloc<float>(size_t(L) * n_in);
    float* static_raw = use_proj_i8 ? nullptr : arena.alloc<float>(size_t(L) * 200);
    for (int32_t i = 0; i < L; ++i) {
        float* erow = embed_in + size_t(i) * n_in;
        const uint64_t* f = feats6 + size_t(i) * 6;
        for (int32_t t = 0; t < w.n_tables; ++t) {
            const auto& tb = w.tables[t];
            uint32_t h[4];
            murmurhash3_x86_128_u64(f[tb.col], tb.seed, h);
            const uint32_t r0 = h[0] % static_cast<uint32_t>(tb.rows);
            const uint32_t r1 = h[1] % static_cast<uint32_t>(tb.rows);
            const uint32_t r2 = h[2] % static_cast<uint32_t>(tb.rows);
            const uint32_t r3 = h[3] % static_cast<uint32_t>(tb.rows);
            const float* e0 = tb.E + size_t(r0) * 96;
            const float* e1 = tb.E + size_t(r1) * 96;
            const float* e2 = tb.E + size_t(r2) * 96;
            const float* e3 = tb.E + size_t(r3) * 96;
            float* dst = erow + size_t(t) * 96;
            for (int32_t d = 0; d < 96; d += 16) {
                __m512 s = _mm512_add_ps(_mm512_loadu_ps(e0 + d), _mm512_loadu_ps(e1 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(e2 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(e3 + d));
                _mm512_storeu_ps(dst + d, s);
            }
        }
        int32_t rid = row_ids[i];
        if (use_proj_i8) {
            float* dst = erow + sv_off;
            if (rid >= 0 && rid < model.vectors_rows) {
                const int8_t* qrow = w.static_proj_q + size_t(rid) * 96;
                __m512 vs = _mm512_set1_ps(w.static_proj_s[rid]);
                for (int32_t d = 0; d < 96; d += 16) {
                    __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + d));
                    __m512 fv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q8)), vs);
                    _mm512_storeu_ps(dst + d, fv);
                }
            } else {
                std::memset(dst, 0, 96 * sizeof(float));
            }
        } else {
            float* srow = static_raw + size_t(i) * 200;
            if (rid >= 0 && rid < model.vectors_rows) {
                std::memcpy(srow, model.vectors + size_t(rid) * 200, 200 * sizeof(float));
            } else {
                std::memset(srow, 0, 200 * sizeof(float));
            }
        }
    }

    if (!use_proj_i8) {
        // Static vector linear projection (200 -> 96) directly into last 96 cols of embed_in
        float* static_proj = arena.alloc<float>(size_t(L) * 96);
        if (use_int8) {
            gemm_int8_vnni_packed(static_raw, L, w.static_w_i8, static_proj, arena);
        } else {
            gemm_fp32_packed(static_raw, L, w.static_w_f32, static_proj);
        }
        for (int32_t i = 0; i < L; ++i) {
            if (row_ids[i] < 0) {
                std::memset(embed_in + size_t(i) * n_in + sv_off, 0, 96 * sizeof(float));
            } else {
                std::memcpy(embed_in + size_t(i) * n_in + sv_off, static_proj + size_t(i) * 96, 96 * sizeof(float));
            }
        }
    }

    // 2. Embed Maxout(96, 3, n_in) + LayerNorm -> into padded buffer rows [4 .. 4+L)
    const int32_t P = L + 8; // exact pad=4 before and after
    float* buf_a = arena.alloc<float>(size_t(P) * 96);
    float* buf_b = arena.alloc<float>(size_t(P) * 96);
    std::memset(buf_a, 0, 4 * 96 * sizeof(float));
    std::memset(buf_a + size_t(4 + L) * 96, 0, 4 * 96 * sizeof(float));

    float* tmp288 = arena.alloc<float>(size_t(P) * 288);
    if (use_int8) {
        gemm_int8_vnni_packed(embed_in, L, w.embed_maxout_i8, tmp288, arena);
    } else {
        gemm_fp32_packed(embed_in, L, w.embed_maxout_f32, tmp288);
    }
    maxout3_ln_96(tmp288, w.embed_maxout_f32.b, w.embed_ln_g, w.embed_ln_b, nullptr, buf_a + 4 * 96, L);

    // 3. Four Residual Maxout(window=1) CNN layers over all P = L+8 rows
    float* win288 = arena.alloc<float>(size_t(P) * 288);
    float* cur = buf_a;
    float* nxt = buf_b;
    for (int32_t layer = 0; layer < 4; ++layer) {
        // expand_window(window_size=1): [prev, cur, next] with zero at borders
        for (int32_t r = 0; r < P; ++r) {
            float* dst = win288 + size_t(r) * 288;
            if (r > 0) std::memcpy(dst, cur + size_t(r - 1) * 96, 96 * sizeof(float));
            else       std::memset(dst, 0, 96 * sizeof(float));
            std::memcpy(dst + 96, cur + size_t(r) * 96, 96 * sizeof(float));
            if (r + 1 < P) std::memcpy(dst + 192, cur + size_t(r + 1) * 96, 96 * sizeof(float));
            else           std::memset(dst + 192, 0, 96 * sizeof(float));
        }
        if (use_int8) {
            gemm_int8_vnni_packed(win288, P, w.cnn_i8[layer], tmp288, arena);
        } else {
            gemm_fp32_packed(win288, P, w.cnn_f32[layer], tmp288);
        }
        maxout3_ln_96(tmp288, w.cnn_f32[layer].b, w.cnn_ln_g[layer], w.cnn_ln_b[layer], cur, nxt, P);
        std::swap(cur, nxt);
    }

    std::memcpy(out_tokvecs, cur + 4 * 96, size_t(L) * 96 * sizeof(float));
    arena.restore(mark);
}

// ============================================================================
// Tagger
// ============================================================================
void run_tagger(
    const ModelData& model,
    bool             use_int8,
    int32_t          L,
    const float*     tokvecs,
    int32_t*         out_tags,
    ScratchArena&    arena
) {
    if (L <= 0) return;
    size_t mark = arena.save();
    float* logits = arena.alloc<float>(size_t(L) * 49);
    if (use_int8) {
        gemm_int8_vnni_packed(tokvecs, L, model.tagger_i8, logits, arena);
    } else {
        gemm_fp32_packed(tokvecs, L, model.tagger_f32, logits);
    }
    const float* b = model.tagger_f32.b;
    for (int32_t i = 0; i < L; ++i) {
        const float* row = logits + size_t(i) * 49;
        int32_t best_j = 0;
        float best_v = row[0] + b[0];
        for (int32_t j = 1; j < 49; ++j) {
            float v = row[j] + b[j];
            if (v > best_v) { best_v = v; best_j = j; }
        }
        out_tags[i] = best_j;
    }
    arena.restore(mark);
}

// ============================================================================
// PrecomputableAffine: Linear(128, 96) + Linear(nF*384, 128)
// ============================================================================
void run_precompute_affine(
    const PackedLinearFP32& t2v_f32,
    const PackedLinearINT8& t2v_i8,
    const PackedLinearFP32& pre_f32,
    const PackedLinearINT8& pre_i8,
    const float*            pre_pad,
    bool                    use_int8,
    int32_t                 L,
    int32_t                 nF,
    const float*            tokvecs,
    float*                  out_cache,
    ScratchArena&           arena
) {
    const int32_t stride = nF * 384;
    std::memcpy(out_cache, pre_pad, size_t(stride) * sizeof(float));
    if (L <= 0) return;

    size_t mark = arena.save();
    float* h128 = arena.alloc<float>(size_t(L) * 128);
    if (use_int8) {
        gemm_int8_vnni_packed(tokvecs, L, t2v_i8, h128, arena);
    } else {
        gemm_fp32_packed(tokvecs, L, t2v_f32, h128);
    }
    const float* tb = t2v_f32.b;
    for (int32_t i = 0; i < L; ++i) {
        float* row = h128 + size_t(i) * 128;
        for (int32_t j = 0; j < 128; j += 16) {
            _mm512_storeu_ps(row + j, _mm512_add_ps(_mm512_loadu_ps(row + j), _mm512_loadu_ps(tb + j)));
        }
    }
    if (use_int8) {
        gemm_int8_vnni_packed(h128, L, pre_i8, out_cache + stride, arena);
    } else {
        gemm_fp32_packed(h128, L, pre_f32, out_cache + stride);
    }
    arena.restore(mark);
}

// ============================================================================
// Fused AVX-512 sum_state_features + bias + maxout(3) -> hidden[128]
// ============================================================================
void sum_features_maxout3_128(
    const float*   cache,
    const int32_t* token_ids,
    int32_t        nF,
    const float*   bias384,
    float*         out128
) {
    const int32_t stride = nF * 384;
    const float* data = cache + stride;
    alignas(64) float acc[384];
    for (int32_t o = 0; o < 384; o += 16) {
        _mm512_store_ps(acc + o, _mm512_loadu_ps(bias384 + o));
    }
    for (int32_t f = 0; f < nF; ++f) {
        const int32_t tid = token_ids[f];
        const float* feat = (tid < 0) ? (cache + f * 384) : (data + size_t(tid) * stride + f * 384);
        for (int32_t o = 0; o < 384; o += 16) {
            _mm512_store_ps(acc + o, _mm512_add_ps(_mm512_load_ps(acc + o), _mm512_loadu_ps(feat + o)));
        }
    }
    for (int32_t j = 0; j < 128; ++j) {
        float v0 = acc[j * 3 + 0];
        float v1 = acc[j * 3 + 1];
        float v2 = acc[j * 3 + 2];
        float best = v0;
        if (v1 > best) best = v1;
        if (v2 > best) best = v2;
        out128[j] = best;
    }
}

void matvec_fp32_128(const float* W, const float* b, const float* x, float* out, int32_t N) {
    __m512 vx[8];
    for (int k = 0; k < 8; ++k) vx[k] = _mm512_loadu_ps(x + k * 16);
    for (int32_t n = 0; n < N; ++n) {
        const float* row = W + size_t(n) * 128;
        __m512 sum = _mm512_setzero_ps();
        for (int k = 0; k < 8; ++k) {
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(row + k * 16), vx[k], sum);
        }
        out[n] = _mm512_reduce_add_ps(sum) + (b ? b[n] : 0.0f);
    }
}

} // namespace scilg
