#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "sci_lg_model.hpp"

namespace scilg {

// Thread-local bump arena that grows cleanly without per-call malloc/VirtualAlloc.
struct ScratchArena {
    uint8_t* ptr = nullptr;
    size_t   cap = 0;
    size_t   off = 0;

    ScratchArena() = default;
    ~ScratchArena();
    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    void reset() noexcept;

    void reserve(size_t bytes);

    template <typename T>
    T* alloc(size_t count) {
        size_t need = count * sizeof(T);
        size_t aligned = (off + 63) & ~size_t(63);
        if (aligned + need > cap) {
            // Should rarely trigger after warmup; caller can also pre-reserve
            grow(aligned + need);
            aligned = (off + 63) & ~size_t(63);
        }
        T* out = reinterpret_cast<T*>(ptr + aligned);
        off = aligned + need;
        return out;
    }

    size_t save() const noexcept { return off; }
    void   restore(size_t mark) noexcept { off = mark; }

private:
    // An allocation made before growth can still be used by the current document.
    std::vector<uint8_t*> retired;
    void grow(size_t min_cap);
};

// Exact mirror of thinc/backends/numpy_ops.pyx MurmurHash3_x86_128_uint64
#ifdef __CUDACC__
__host__ __device__
#endif
inline void murmurhash3_x86_128_u64(uint64_t val, uint32_t seed, uint32_t out[4]) noexcept {
    uint64_t h1 = val;
    h1 *= 0x87c37b91114253d5ULL;
    h1 = (h1 << 31) | (h1 >> 33);
    h1 *= 0x4cf5ad432745937fULL;
    h1 ^= seed;
    h1 ^= 8;
    uint64_t h2 = seed;
    h2 ^= 8;
    h1 += h2;
    h2 += h1;
    h1 ^= h1 >> 33;
    h1 *= 0xff51afd7ed558ccdULL;
    h1 ^= h1 >> 33;
    h1 *= 0xc4ceb9fe1a85ec53ULL;
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 33;
    h2 *= 0xff51afd7ed558ccdULL;
    h2 ^= h2 >> 33;
    h2 *= 0xc4ceb9fe1a85ec53ULL;
    h2 ^= h2 >> 33;
    h1 += h2;
    h2 += h1;
    out[0] = static_cast<uint32_t>(h1 & 0xffffffffu);
    out[1] = static_cast<uint32_t>(h1 >> 32);
    out[2] = static_cast<uint32_t>(h2 & 0xffffffffu);
    out[3] = static_cast<uint32_t>(h2 >> 32);
}

// Pack weights for AVX-512 FP32 (NR=32) and VNNI INT8 (NR=16)
void pack_linear_fp32(PackedLinearFP32& dst, const float* W, const float* b, int32_t N, int32_t K);
void pack_linear_int8(PackedLinearINT8& dst, const float* W, const float* b, int32_t N, int32_t K);

// C(M, N) = A(M, K) @ W(N, K)^T (+ optional bias added separately)
void gemm_fp32_packed(const float* A, int32_t M, const PackedLinearFP32& W, float* C);

// Quantize A(M, K) per-row to uint8 and compute C(M, N) = dequant(A_q @ W_q^T)
// Uses arena for temporary q_a / scales / mins.
void gemm_int8_vnni_packed(const float* A, int32_t M, const PackedLinearINT8& W, float* C, ScratchArena& arena);

// Fused Maxout(nP=3) + bias + optional residual + LayerNorm(width=96, eps=1e-8)
void maxout3_ln_96(const float* in288, const float* bias288, const float* ln_g96, const float* ln_b96,
                   const float* residual96, float* out96, int32_t M);

// Run full Tok2Vec (MultiHashEmbed + StaticVectors + EmbedMaxout/LN + 4xCNN Maxout/Res/LN with exact pad=4)
// Writes L x 96 output to out_tokvecs. Uses thread-local arena with zero heap allocations.
void run_tok2vec_doc(
    const ModelData&      model,
    const Tok2VecWeights& w,
    bool                  use_int8,
    int32_t               L,
    const uint64_t*       feats6,     // [L * 6]
    const int32_t*        row_ids,    // [L]
    float*                out_tokvecs, // [L * 96]
    ScratchArena&         arena
);

// Tagger: argmax_n (tokvecs[m] @ W[n] + b[n]) over 49 tags
void run_tagger(
    const ModelData& model,
    bool             use_int8,
    int32_t          L,
    const float*     tokvecs,   // [L * 96]
    int32_t*         out_tags,  // [L]
    ScratchArena&    arena
);

// Precompute hidden state features for parser or ner:
// token_h = Linear(128, 96)(tokvecs) + b  -> (L, 128)
// cache[0] = pad (nF, 384)
// cache[1..L] = token_h @ pre_w^T -> (L, nF * 384)
void run_precompute_affine(
    const PackedLinearFP32& t2v_f32,
    const PackedLinearINT8& t2v_i8,
    const PackedLinearFP32& pre_f32,
    const PackedLinearINT8& pre_i8,
    const float*            pre_pad,    // (nF * 384)
    bool                    use_int8,
    int32_t                 L,
    int32_t                 nF,
    const float*            tokvecs,    // (L, 96)
    float*                  out_cache,  // ((L + 1) * nF * 384)
    ScratchArena&           arena
);

// AVX-512 fused sum_state_features + bias + maxout(nP=3) -> hidden(128)
void sum_features_maxout3_128(
    const float*   cache,      // ((L + 1) * nF * 384)
    const int32_t* token_ids,  // [nF], -1 means pad row 0
    int32_t        nF,
    const float*   bias384,    // (384)
    float*         out128      // (128)
);

// Small matvec: out[N] = W(N, 128) @ x[128] + b[N]
void matvec_fp32_128(const float* W, const float* b, const float* x, float* out, int32_t N);

} // namespace scilg
