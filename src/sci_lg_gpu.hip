#define SCI_LG_BUILD_GPU_DLL
#include "sci_lg_gpu.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void set_err(char* buf, int32_t cap, const std::string& msg) {
    if (!buf || cap <= 0) return;
    int32_t n = std::min(cap - 1, static_cast<int32_t>(msg.size()));
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        set_err(err_buf, err_cap, std::string(#expr) + ": " + hipGetErrorString(_e)); \
        return nullptr; \
    } \
} while (0)

#define HIP_CHECK_RC(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        set_err(err_buf, err_cap, std::string(#expr) + ": " + hipGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

#define RB_CHECK(expr) do { \
    rocblas_status _s = (expr); \
    if (_s != rocblas_status_success) { \
        set_err(err_buf, err_cap, std::string(#expr) + ": rocblas status " + std::to_string(int(_s))); \
        return nullptr; \
    } \
} while (0)

#define RB_CHECK_RC(expr) do { \
    rocblas_status _s = (expr); \
    if (_s != rocblas_status_success) { \
        set_err(err_buf, err_cap, std::string(#expr) + ": rocblas status " + std::to_string(int(_s))); \
        return -1; \
    } \
} while (0)

// ============================================================================
// Device Kernels
// ============================================================================
__device__ __forceinline__ void dev_murmur3_128_u64(uint64_t val, uint32_t seed, uint32_t out[4]) {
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

struct DevHashTable {
    const float* E;
    int32_t rows;
    int32_t col;
    uint32_t seed;
};

__global__ void kern_f32_to_f16(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void kern_hash_embed_gather(
    int32_t N,
    int32_t n_tables,
    DevHashTable t0, DevHashTable t1, DevHashTable t2,
    DevHashTable t3, DevHashTable t4, DevHashTable t5,
    const uint64_t* __restrict__ feats6,
    const int32_t*  __restrict__ row_ids,
    const float*    __restrict__ vectors,
    int32_t         vec_rows,
    float*          __restrict__ out_embed_in, // (N, (n_tables+1)*96)
    float*          __restrict__ out_static    // (N, 200)
) {
    int32_t i = blockIdx.x;
    if (i >= N) return;
    int32_t tid = threadIdx.x; // 96 threads or 128 threads
    const int32_t n_in = (n_tables + 1) * 96;
    const uint64_t* f = feats6 + size_t(i) * 6;
    DevHashTable tables[6] = {t0, t1, t2, t3, t4, t5};

    if (tid < 96) {
        float* erow = out_embed_in + size_t(i) * n_in;
        for (int32_t t = 0; t < n_tables; ++t) {
            uint32_t h[4];
            dev_murmur3_128_u64(f[tables[t].col], tables[t].seed, h);
            uint32_t rr = static_cast<uint32_t>(tables[t].rows);
            const float* E = tables[t].E;
            float s = E[size_t(h[0] % rr) * 96 + tid]
                    + E[size_t(h[1] % rr) * 96 + tid]
                    + E[size_t(h[2] % rr) * 96 + tid]
                    + E[size_t(h[3] % rr) * 96 + tid];
            erow[t * 96 + tid] = s;
        }
    }
    int32_t rid = row_ids[i];
    float* srow = out_static + size_t(i) * 200;
    if (rid >= 0 && rid < vec_rows) {
        const float* vr = vectors + size_t(rid) * 200;
        for (int32_t d = tid; d < 200; d += blockDim.x) srow[d] = vr[d];
    } else {
        for (int32_t d = tid; d < 200; d += blockDim.x) srow[d] = 0.0f;
    }
}

__global__ void kern_hash_embed_gather_proj_i8(
    int32_t N,
    int32_t n_tables,
    DevHashTable t0, DevHashTable t1, DevHashTable t2,
    DevHashTable t3, DevHashTable t4, DevHashTable t5,
    const uint64_t* __restrict__ feats6,
    const int32_t*  __restrict__ row_ids,
    const int8_t*   __restrict__ proj_q,
    const float*    __restrict__ proj_s,
    int32_t         vec_rows,
    float*          __restrict__ out_embed_in // (N, (n_tables+1)*96)
) {
    int32_t i = blockIdx.x;
    int32_t tid = threadIdx.x; // 96 threads
    if (i >= N || tid >= 96) return;
    const int32_t n_in = (n_tables + 1) * 96;
    const uint64_t* f = feats6 + size_t(i) * 6;
    DevHashTable tables[6] = {t0, t1, t2, t3, t4, t5};

    float* erow = out_embed_in + size_t(i) * n_in;
    for (int32_t t = 0; t < n_tables; ++t) {
        uint32_t h[4];
        dev_murmur3_128_u64(f[tables[t].col], tables[t].seed, h);
        uint32_t rr = static_cast<uint32_t>(tables[t].rows);
        const float* E = tables[t].E;
        float s = E[size_t(h[0] % rr) * 96 + tid]
                + E[size_t(h[1] % rr) * 96 + tid]
                + E[size_t(h[2] % rr) * 96 + tid]
                + E[size_t(h[3] % rr) * 96 + tid];
        erow[t * 96 + tid] = s;
    }
    int32_t rid = row_ids[i];
    if (rid >= 0 && rid < vec_rows) {
        erow[n_tables * 96 + tid] = static_cast<float>(proj_q[size_t(rid) * 96 + tid]) * proj_s[rid];
    } else {
        erow[n_tables * 96 + tid] = 0.0f;
    }
}

__global__ void kern_scatter_static_proj(
    int32_t N,
    int32_t n_in,
    int32_t sv_off,
    const int32_t* __restrict__ row_ids,
    const float*   __restrict__ proj96,
    float*         __restrict__ embed_in
) {
    int32_t i = blockIdx.x;
    int32_t d = threadIdx.x;
    if (i >= N || d >= 96) return;
    embed_in[size_t(i) * n_in + sv_off + d] = (row_ids[i] < 0) ? 0.0f : proj96[size_t(i) * 96 + d];
}

// Each block handles one row of width 96 (32 threads x 3 elements, wave32 shuffle reduction!)
__global__ void kern_maxout3_ln_96(
    int32_t M,
    const float* __restrict__ in288,
    const float* __restrict__ bias288,
    const float* __restrict__ ln_g96,
    const float* __restrict__ ln_b96,
    const float* __restrict__ residual96, // nullable
    const uint32_t* __restrict__ out_row_map, // nullable (maps token idx -> padded idx)
    float*       __restrict__ out96
) {
    int32_t m = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (m >= M) return;
    int32_t lane = threadIdx.x & 31;

    const float* x = in288 + size_t(m) * 288;
    float v[3];
    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int o = lane + j * 32;
        float a = x[o * 3 + 0] + bias288[o * 3 + 0];
        float b = x[o * 3 + 1] + bias288[o * 3 + 1];
        float c = x[o * 3 + 2] + bias288[o * 3 + 2];
        float best = fmaxf(a, fmaxf(b, c));
        v[j] = best;
        local_sum += best;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    float mu = local_sum * (1.0f / 96.0f);

    float local_var = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float d = v[j] - mu;
        local_var += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_var += __shfl_xor(local_var, off, 32);
    float inv_std = rsqrtf(local_var * (1.0f / 96.0f) + 1e-8f);

    int32_t dst_row = out_row_map ? static_cast<int32_t>(out_row_map[m]) : m;
    float* dst = out96 + size_t(dst_row) * 96;
    const float* res = residual96 ? (residual96 + size_t(m) * 96) : nullptr;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int o = lane + j * 32;
        float y = (v[j] - mu) * inv_std * ln_g96[o] + ln_b96[o];
        if (res) y += res[o];
        dst[o] = y;
    }
}

__global__ void kern_expand_window_pad4(
    int32_t P_total,
    const float* __restrict__ cur96,
    float*       __restrict__ win288
) {
    int32_t r = blockIdx.x;
    int32_t d = threadIdx.x;
    if (r >= P_total || d >= 96) return;
    float* dst = win288 + size_t(r) * 288;
    dst[d]       = (r > 0)           ? cur96[size_t(r - 1) * 96 + d] : 0.0f;
    dst[96 + d]  = cur96[size_t(r) * 96 + d];
    dst[192 + d] = (r + 1 < P_total) ? cur96[size_t(r + 1) * 96 + d] : 0.0f;
}

__global__ void kern_unpad_tokvecs(
    int32_t N,
    const uint32_t* __restrict__ tok_to_pad,
    const float*    __restrict__ padded96,
    float*          __restrict__ out96
) {
    int32_t i = blockIdx.x;
    int32_t d = threadIdx.x;
    if (i >= N || d >= 96) return;
    out96[size_t(i) * 96 + d] = padded96[size_t(tok_to_pad[i]) * 96 + d];
}

__global__ void kern_add_bias_inplace(int32_t M, int32_t N, float* __restrict__ X, const float* __restrict__ b) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(M) * N;
    if (idx < tot) X[idx] += b[idx % N];
}

__global__ void kern_tagger_argmax(
    int32_t N,
    const float* __restrict__ logits49,
    const float* __restrict__ bias49,
    int32_t*     __restrict__ out_tags
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* row = logits49 + size_t(i) * 49;
    int32_t best = 0;
    float best_v = row[0] + bias49[0];
    for (int32_t j = 1; j < 49; ++j) {
        float v = row[j] + bias49[j];
        if (v > best_v) { best_v = v; best = j; }
    }
    out_tags[i] = best;
}

// Pure-GPU BiluoPushDown NER decoder (1 thread per doc) for ner_only fast path!
// Moves are fixed for en_core_sci_lg 0.5.4: 0=B, 1=I, 2=L, 3=U, 4=U-(blocked), 5=O
__global__ void kern_biluo_decode(
    int32_t n_docs,
    const uint32_t* __restrict__ doc_offsets,
    const float*    __restrict__ ner_cache, // (total_tokens, 1152)
    const float*    __restrict__ pre_pad,   // (1152)
    const float*    __restrict__ pre_b,     // (384)
    const float*    __restrict__ up_w,      // (6, 128)
    const float*    __restrict__ up_b,      // (6)
    const uint8_t*  __restrict__ is_space,  // (total_tokens)
    uint8_t*        __restrict__ out_iob    // (total_tokens)
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_docs) return;
    uint32_t s = doc_offsets[d];
    uint32_t e = doc_offsets[d + 1];
    int32_t L = static_cast<int32_t>(e - s);
    if (L <= 0) return;

    for (int32_t i = 0; i < L; ++i) out_iob[s + i] = 2; // O

    bool ent_open = false;
    int32_t ent_start = -1;
    float h128[128];

    for (int32_t b_i = 0; b_i < L; ++b_i) {
        int32_t id0 = b_i;
        int32_t id1 = ent_open ? ent_start : -1;
        int32_t id2 = ent_open ? (b_i - 1) : -1;
        const float* f0 = ner_cache + size_t(s + id0) * 1152;
        const float* f1 = (id1 < 0) ? (pre_pad + 384) : (ner_cache + size_t(s + id1) * 1152 + 384);
        const float* f2 = (id2 < 0) ? (pre_pad + 768) : (ner_cache + size_t(s + id2) * 1152 + 768);

        for (int32_t j = 0; j < 128; ++j) {
            float v0 = f0[j*3+0] + f1[j*3+0] + f2[j*3+0] + pre_b[j*3+0];
            float v1 = f0[j*3+1] + f1[j*3+1] + f2[j*3+1] + pre_b[j*3+1];
            float v2 = f0[j*3+2] + f1[j*3+2] + f2[j*3+2] + pre_b[j*3+2];
            h128[j] = fmaxf(v0, fmaxf(v1, v2));
        }
        float scores[6];
        for (int32_t m = 0; m < 6; ++m) {
            float acc = up_b[m];
            const float* wr = up_w + m * 128;
            for (int32_t j = 0; j < 128; ++j) acc += wr[j] * h128[j];
            scores[m] = acc;
        }
        int32_t buf_len = L - b_i;
        bool b0_space = (is_space[s + b_i] != 0);
        bool valid[6];
        valid[0] = (!ent_open && buf_len >= 2 && !b0_space); // B-ENTITY
        valid[1] = (ent_open && buf_len >= 2);              // I-ENTITY
        valid[2] = ent_open;                                // L-ENTITY
        valid[3] = (!ent_open && !b0_space);                // U-ENTITY
        valid[4] = false;                                   // U- (blocked only)
        valid[5] = !ent_open;                               // O

        int32_t best = 5;
        float best_v = -1e30f;
        for (int32_t m = 0; m < 6; ++m) {
            if (valid[m] && scores[m] > best_v) { best_v = scores[m]; best = m; }
        }
        if (best == 0) { ent_open = true; ent_start = b_i; }
        else if (best == 2) {
            out_iob[s + ent_start] = 3;
            for (int32_t k = ent_start + 1; k <= b_i; ++k) out_iob[s + k] = 1;
            ent_open = false; ent_start = -1;
        } else if (best == 3) {
            out_iob[s + b_i] = 3;
        }
    }
}

struct DevLinear {
    float*  f32 = nullptr;
    __half* f16 = nullptr;
    float*  b   = nullptr;
    int32_t N = 0, K = 0;
};

struct DevTok2Vec {
    int32_t n_tables = 0;
    DevHashTable tables[6]{};
    float* emb_allocs[6]{};
    DevLinear static_w;
    int8_t* proj_q = nullptr;
    float*  proj_s = nullptr;
    DevLinear embed_maxout;
    float* embed_ln_g = nullptr;
    float* embed_ln_b = nullptr;
    DevLinear cnn[4];
    float* cnn_ln_g[4]{};
    float* cnn_ln_b[4]{};
};

static void free_linear(DevLinear& l) {
    if (l.f32) hipFree(l.f32);
    if (l.f16) hipFree(l.f16);
    if (l.b)   hipFree(l.b);
    l = {};
}

static void free_t2v(DevTok2Vec& t) {
    for (int i = 0; i < 6; ++i) if (t.emb_allocs[i]) hipFree(t.emb_allocs[i]);
    free_linear(t.static_w);
    if (t.proj_q) hipFree(t.proj_q);
    if (t.proj_s) hipFree(t.proj_s);
    free_linear(t.embed_maxout);
    if (t.embed_ln_g) hipFree(t.embed_ln_g);
    if (t.embed_ln_b) hipFree(t.embed_ln_b);
    for (int i = 0; i < 4; ++i) {
        free_linear(t.cnn[i]);
        if (t.cnn_ln_g[i]) hipFree(t.cnn_ln_g[i]);
        if (t.cnn_ln_b[i]) hipFree(t.cnn_ln_b[i]);
    }
    t = {};
}

} // namespace

struct SciLgGpuCtx {
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;

    // Resident weights (FP32 + FP16)
    int32_t vectors_proj_i8 = 0;
    float* vectors_f32 = nullptr;
    int32_t vec_rows = 0, vec_cols = 0;

    DevTok2Vec main_t2v;
    DevLinear tagger;
    DevLinear parser_t2v;
    DevLinear parser_pre;

    DevTok2Vec ner_t2v;
    DevLinear ner_t2v_lin;
    DevLinear ner_pre;
    float* ner_pre_b = nullptr;
    float* ner_pre_pad = nullptr;
    float* ner_up_w = nullptr;
    float* ner_up_b = nullptr;

    // Reusable dynamic workspace buffers
    int32_t cap_docs = 0;
    int32_t cap_tokens = 0;
    int32_t cap_padded = 0;

    uint32_t* d_doc_offsets = nullptr;
    uint32_t* d_tok_to_pad = nullptr;
    uint64_t* d_feats = nullptr;
    int32_t*  d_row_ids = nullptr;
    uint8_t*  d_is_space = nullptr;

    float* d_embed_in = nullptr;
    float* d_static_raw = nullptr;
    float* d_static_proj = nullptr;
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_win288 = nullptr;
    float* d_tmp288 = nullptr;
    float* d_tokvecs = nullptr;
    float* d_logits = nullptr;
    int32_t* d_tags = nullptr;
    float* d_h128 = nullptr;
    float* d_pcache = nullptr;
    float* d_ncache = nullptr;
    uint8_t* d_iob = nullptr;
    __half* d_act_f16 = nullptr;
    size_t cap_act_f16 = 0;

    // Reusable host pinned staging buffers
    uint64_t* h_feats = nullptr;
    int32_t*  h_row_ids = nullptr;
    uint8_t*  h_is_space = nullptr;
    uint32_t* h_doc_offsets = nullptr;
    uint32_t* h_tok_to_pad = nullptr;

    ~SciLgGpuCtx() {
        free_t2v(main_t2v);
        free_linear(tagger);
        free_linear(parser_t2v);
        free_linear(parser_pre);
        free_t2v(ner_t2v);
        free_linear(ner_t2v_lin);
        free_linear(ner_pre);
        if (ner_pre_b) hipFree(ner_pre_b);
        if (ner_pre_pad) hipFree(ner_pre_pad);
        if (ner_up_w) hipFree(ner_up_w);
        if (ner_up_b) hipFree(ner_up_b);
        if (vectors_f32) hipFree(vectors_f32);

        if (d_doc_offsets) hipFree(d_doc_offsets);
        if (d_tok_to_pad) hipFree(d_tok_to_pad);
        if (d_feats) hipFree(d_feats);
        if (d_row_ids) hipFree(d_row_ids);
        if (d_is_space) hipFree(d_is_space);
        if (d_embed_in) hipFree(d_embed_in);
        if (d_static_raw) hipFree(d_static_raw);
        if (d_static_proj) hipFree(d_static_proj);
        if (d_buf_a) hipFree(d_buf_a);
        if (d_buf_b) hipFree(d_buf_b);
        if (d_win288) hipFree(d_win288);
        if (d_tmp288) hipFree(d_tmp288);
        if (d_tokvecs) hipFree(d_tokvecs);
        if (d_logits) hipFree(d_logits);
        if (d_tags) hipFree(d_tags);
        if (d_h128) hipFree(d_h128);
        if (d_pcache) hipFree(d_pcache);
        if (d_ncache) hipFree(d_ncache);
        if (d_iob) hipFree(d_iob);
        if (d_act_f16) hipFree(d_act_f16);

        if (h_feats) hipHostFree(h_feats);
        if (h_row_ids) hipHostFree(h_row_ids);
        if (h_is_space) hipHostFree(h_is_space);
        if (h_doc_offsets) hipHostFree(h_doc_offsets);
        if (h_tok_to_pad) hipHostFree(h_tok_to_pad);

        if (rb) rocblas_destroy_handle(rb);
        if (stream) hipStreamDestroy(stream);
    }

    int32_t ensure_capacity(int32_t n_docs, int32_t N, int32_t P_total, char* err_buf, int32_t err_cap) {
        if (n_docs > cap_docs) {
            if (d_doc_offsets) hipFree(d_doc_offsets);
            if (h_doc_offsets) hipHostFree(h_doc_offsets);
            cap_docs = std::max(n_docs, cap_docs * 2);
            HIP_CHECK_RC(hipMalloc(&d_doc_offsets, size_t(cap_docs + 1) * sizeof(uint32_t)));
            HIP_CHECK_RC(hipHostMalloc(&h_doc_offsets, size_t(cap_docs + 1) * sizeof(uint32_t)));
        }
        if (N > cap_tokens) {
            auto realloc_d = [](auto*& p, size_t bytes) -> hipError_t {
                if (p) hipFree(p);
                return hipMalloc(&p, bytes);
            };
            auto realloc_h = [](auto*& p, size_t bytes) -> hipError_t {
                if (p) hipHostFree(p);
                return hipHostMalloc(&p, bytes);
            };
            cap_tokens = std::max(N, cap_tokens * 2);
            size_t nt = size_t(cap_tokens);
            HIP_CHECK_RC(realloc_d(d_tok_to_pad, nt * sizeof(uint32_t)));
            HIP_CHECK_RC(realloc_d(d_feats, nt * 6 * sizeof(uint64_t)));
            HIP_CHECK_RC(realloc_d(d_row_ids, nt * sizeof(int32_t)));
            HIP_CHECK_RC(realloc_d(d_is_space, nt * sizeof(uint8_t)));
            HIP_CHECK_RC(realloc_d(d_embed_in, nt * 672 * sizeof(float)));
            if (!vectors_proj_i8) {
                HIP_CHECK_RC(realloc_d(d_static_raw, nt * 200 * sizeof(float)));
                HIP_CHECK_RC(realloc_d(d_static_proj, nt * 96 * sizeof(float)));
            }
            HIP_CHECK_RC(realloc_d(d_tokvecs, nt * 96 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_logits, nt * 49 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_tags, nt * sizeof(int32_t)));
            HIP_CHECK_RC(realloc_d(d_h128, nt * 128 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_pcache, nt * 3072 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_ncache, nt * 1152 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_iob, nt * sizeof(uint8_t)));

            HIP_CHECK_RC(realloc_h(h_tok_to_pad, nt * sizeof(uint32_t)));
            HIP_CHECK_RC(realloc_h(h_feats, nt * 6 * sizeof(uint64_t)));
            HIP_CHECK_RC(realloc_h(h_row_ids, nt * sizeof(int32_t)));
            HIP_CHECK_RC(realloc_h(h_is_space, nt * sizeof(uint8_t)));
        }
        if (P_total > cap_padded) {
            auto realloc_d = [](auto*& p, size_t bytes) -> hipError_t {
                if (p) hipFree(p);
                return hipMalloc(&p, bytes);
            };
            cap_padded = std::max(P_total, cap_padded * 2);
            size_t np = size_t(cap_padded);
            HIP_CHECK_RC(realloc_d(d_buf_a, np * 96 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_buf_b, np * 96 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_win288, np * 288 * sizeof(float)));
            HIP_CHECK_RC(realloc_d(d_tmp288, np * 288 * sizeof(float)));
        }
        size_t need_f16 = std::max(size_t(cap_tokens) * 672, size_t(cap_padded) * 288);
        if (need_f16 > cap_act_f16) {
            if (d_act_f16) hipFree(d_act_f16);
            cap_act_f16 = need_f16;
            HIP_CHECK_RC(hipMalloc(&d_act_f16, cap_act_f16 * sizeof(__half)));
        }
        return 0;
    }

    int32_t gemm(int32_t use_fp16, int32_t M, const DevLinear& W, const float* d_A, float* d_C, char* err_buf, int32_t err_cap) {
        const float alpha = 1.0f, beta = 0.0f;
        if (!use_fp16) {
            RB_CHECK_RC(rocblas_sgemm(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                W.N, M, W.K, &alpha, W.f32, W.K, d_A, W.K, &beta, d_C, W.N
            ));
        } else {
            size_t n_elem = size_t(M) * W.K;
            int32_t blk = 256;
            int32_t grd = static_cast<int32_t>((n_elem + blk - 1) / blk);
            kern_f32_to_f16<<<grd, blk, 0, stream>>>(d_A, d_act_f16, n_elem);
            RB_CHECK_RC(rocblas_gemm_ex(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                W.N, M, W.K,
                &alpha,
                W.f16, rocblas_datatype_f16_r, W.K,
                d_act_f16, rocblas_datatype_f16_r, W.K,
                &beta,
                d_C, rocblas_datatype_f32_r, W.N,
                d_C, rocblas_datatype_f32_r, W.N,
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0
            ));
        }
        return 0;
    }

    int32_t run_t2v(int32_t use_fp16, const DevTok2Vec& t2v, int32_t N, int32_t P_total, char* err_buf, int32_t err_cap) {
        const int32_t n_in = (t2v.n_tables + 1) * 96;
        // Zero padded buffers once per tok2vec pass (tiny on 960 GB/s HBM/GDDR6)
        HIP_CHECK_RC(hipMemsetAsync(d_buf_a, 0, size_t(P_total) * 96 * sizeof(float), stream));

        DevHashTable dummy{};
        if (vectors_proj_i8) {
            kern_hash_embed_gather_proj_i8<<<N, 96, 0, stream>>>(
                N, t2v.n_tables,
                t2v.tables[0], t2v.tables[1], t2v.tables[2], t2v.tables[3],
                t2v.n_tables > 4 ? t2v.tables[4] : dummy,
                t2v.n_tables > 5 ? t2v.tables[5] : dummy,
                d_feats, d_row_ids, t2v.proj_q, t2v.proj_s, vec_rows,
                d_embed_in
            );
        } else {
            kern_hash_embed_gather<<<N, 128, 0, stream>>>(
                N, t2v.n_tables,
                t2v.tables[0], t2v.tables[1], t2v.tables[2], t2v.tables[3],
                t2v.n_tables > 4 ? t2v.tables[4] : dummy,
                t2v.n_tables > 5 ? t2v.tables[5] : dummy,
                d_feats, d_row_ids, vectors_f32, vec_rows,
                d_embed_in, d_static_raw
            );
            if (gemm(use_fp16, N, t2v.static_w, d_static_raw, d_static_proj, err_buf, err_cap) != 0) return -1;
            kern_scatter_static_proj<<<N, 96, 0, stream>>>(N, n_in, t2v.n_tables * 96, d_row_ids, d_static_proj, d_embed_in);
        }

        if (gemm(use_fp16, N, t2v.embed_maxout, d_embed_in, d_tmp288, err_buf, err_cap) != 0) return -1;
        kern_maxout3_ln_96<<<(N + 3) / 4, 128, 0, stream>>>(
            N, d_tmp288, t2v.embed_maxout.b, t2v.embed_ln_g, t2v.embed_ln_b,
            nullptr, d_tok_to_pad, d_buf_a
        );

        float* cur = d_buf_a;
        float* nxt = d_buf_b;
        for (int layer = 0; layer < 4; ++layer) {
            kern_expand_window_pad4<<<P_total, 96, 0, stream>>>(P_total, cur, d_win288);
            if (gemm(use_fp16, P_total, t2v.cnn[layer], d_win288, d_tmp288, err_buf, err_cap) != 0) return -1;
            kern_maxout3_ln_96<<<(P_total + 3) / 4, 128, 0, stream>>>(
                P_total, d_tmp288, t2v.cnn[layer].b, t2v.cnn_ln_g[layer], t2v.cnn_ln_b[layer],
                cur, nullptr, nxt
            );
            std::swap(cur, nxt);
        }
        kern_unpad_tokvecs<<<N, 96, 0, stream>>>(N, d_tok_to_pad, cur, d_tokvecs);
        return 0;
    }
};

static int upload_linear(DevLinear& dst, const float* W, const float* b, int32_t N, int32_t K, hipStream_t stream, char* err_buf, int32_t err_cap) {
    dst.N = N; dst.K = K;
    size_t nw = size_t(N) * K;
    HIP_CHECK_RC(hipMalloc(&dst.f32, nw * sizeof(float)));
    HIP_CHECK_RC(hipMemcpyAsync(dst.f32, W, nw * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_CHECK_RC(hipMalloc(&dst.f16, nw * sizeof(__half)));
    kern_f32_to_f16<<<static_cast<int32_t>((nw + 255) / 256), 256, 0, stream>>>(dst.f32, dst.f16, nw);
    if (b) {
        HIP_CHECK_RC(hipMalloc(&dst.b, size_t(N) * sizeof(float)));
        HIP_CHECK_RC(hipMemcpyAsync(dst.b, b, size_t(N) * sizeof(float), hipMemcpyHostToDevice, stream));
    }
    return 0;
}

extern "C" {

SCI_LG_GPU_API SciLgGpuCtx* sci_lg_gpu_create(const SciLgGpuWeights* w, char* err_buf, int32_t err_cap) {
    if (!w) { set_err(err_buf, err_cap, "null weights"); return nullptr; }
    auto* ctx = new SciLgGpuCtx();
    HIP_CHECK(hipStreamCreate(&ctx->stream));
    RB_CHECK(rocblas_create_handle(&ctx->rb));
    RB_CHECK(rocblas_set_stream(ctx->rb, ctx->stream));

    // Upload static vectors once into VRAM (120 MB pre-projected INT8 or 480 MB raw FP32)
    ctx->vec_rows = w->vectors_rows;
    ctx->vec_cols = w->vectors_cols;
    ctx->vectors_proj_i8 = w->vectors_proj_i8;
    if (!w->vectors_proj_i8) {
        size_t vbytes = size_t(w->vectors_rows) * w->vectors_cols * sizeof(float);
        HIP_CHECK(hipMalloc(&ctx->vectors_f32, vbytes));
        HIP_CHECK(hipMemcpyAsync(ctx->vectors_f32, w->vectors, vbytes, hipMemcpyHostToDevice, ctx->stream));
    }

    auto upload_t2v = [&](DevTok2Vec& dst, int32_t n_tab, const float* const* embs,
                          const int32_t* rows, const int32_t* cols, const uint32_t* seeds,
                          const float* sw, const int8_t* pq, const float* ps,
                          const float* emw, const float* emb, const float* elng, const float* elnb,
                          const float* const* cw, const float* const* cb, const float* const* clng, const float* const* clnb) -> bool {
        dst.n_tables = n_tab;
        for (int i = 0; i < n_tab; ++i) {
            size_t nb = size_t(rows[i]) * 96 * sizeof(float);
            if (hipMalloc(&dst.emb_allocs[i], nb) != hipSuccess) return false;
            if (hipMemcpyAsync(dst.emb_allocs[i], embs[i], nb, hipMemcpyHostToDevice, ctx->stream) != hipSuccess) return false;
            dst.tables[i] = {dst.emb_allocs[i], rows[i], cols[i], seeds[i]};
        }
        int32_t n_in = (n_tab + 1) * 96;
        if (w->vectors_proj_i8) {
            size_t qb = size_t(w->vectors_rows) * 96;
            size_t sb = size_t(w->vectors_rows) * sizeof(float);
            if (hipMalloc(&dst.proj_q, qb) != hipSuccess) return false;
            if (hipMalloc(&dst.proj_s, sb) != hipSuccess) return false;
            if (hipMemcpyAsync(dst.proj_q, pq, qb, hipMemcpyHostToDevice, ctx->stream) != hipSuccess) return false;
            if (hipMemcpyAsync(dst.proj_s, ps, sb, hipMemcpyHostToDevice, ctx->stream) != hipSuccess) return false;
        } else {
            if (upload_linear(dst.static_w, sw, nullptr, 96, 200, ctx->stream, err_buf, err_cap) != 0) return false;
        }
        if (upload_linear(dst.embed_maxout, emw, emb, 288, n_in, ctx->stream, err_buf, err_cap) != 0) return false;
        if (hipMalloc(&dst.embed_ln_g, 96 * sizeof(float)) != hipSuccess) return false;
        if (hipMalloc(&dst.embed_ln_b, 96 * sizeof(float)) != hipSuccess) return false;
        hipMemcpyAsync(dst.embed_ln_g, elng, 96 * sizeof(float), hipMemcpyHostToDevice, ctx->stream);
        hipMemcpyAsync(dst.embed_ln_b, elnb, 96 * sizeof(float), hipMemcpyHostToDevice, ctx->stream);
        for (int i = 0; i < 4; ++i) {
            if (upload_linear(dst.cnn[i], cw[i], cb[i], 288, 288, ctx->stream, err_buf, err_cap) != 0) return false;
            if (hipMalloc(&dst.cnn_ln_g[i], 96 * sizeof(float)) != hipSuccess) return false;
            if (hipMalloc(&dst.cnn_ln_b[i], 96 * sizeof(float)) != hipSuccess) return false;
            hipMemcpyAsync(dst.cnn_ln_g[i], clng[i], 96 * sizeof(float), hipMemcpyHostToDevice, ctx->stream);
            hipMemcpyAsync(dst.cnn_ln_b[i], clnb[i], 96 * sizeof(float), hipMemcpyHostToDevice, ctx->stream);
        }
        return true;
    };

    if (!upload_t2v(ctx->main_t2v, 6, w->t2v_emb, w->t2v_emb_rows, w->t2v_emb_cols, w->t2v_emb_seeds,
                    w->t2v_static_w, w->vectors_main_q, w->vectors_main_s,
                    w->t2v_embed_maxout_w, w->t2v_embed_maxout_b, w->t2v_embed_ln_g, w->t2v_embed_ln_b,
                    w->t2v_cnn_w, w->t2v_cnn_b, w->t2v_cnn_ln_g, w->t2v_cnn_ln_b)) {
        delete ctx; return nullptr;
    }
    if (upload_linear(ctx->tagger, w->tagger_w, w->tagger_b, 49, 96, ctx->stream, err_buf, err_cap) != 0) { delete ctx; return nullptr; }
    if (upload_linear(ctx->parser_t2v, w->parser_t2v_w, w->parser_t2v_b, 128, 96, ctx->stream, err_buf, err_cap) != 0) { delete ctx; return nullptr; }
    if (upload_linear(ctx->parser_pre, w->parser_pre_w, nullptr, 3072, 128, ctx->stream, err_buf, err_cap) != 0) { delete ctx; return nullptr; }

    if (!upload_t2v(ctx->ner_t2v, 4, w->ner_t2v_emb, w->ner_t2v_emb_rows, w->ner_t2v_emb_cols, w->ner_t2v_emb_seeds,
                    w->ner_t2v_static_w, w->vectors_ner_q, w->vectors_ner_s,
                    w->ner_t2v_embed_maxout_w, w->ner_t2v_embed_maxout_b, w->ner_t2v_embed_ln_g, w->ner_t2v_embed_ln_b,
                    w->ner_t2v_cnn_w, w->ner_t2v_cnn_b, w->ner_t2v_cnn_ln_g, w->ner_t2v_cnn_ln_b)) {
        delete ctx; return nullptr;
    }
    if (upload_linear(ctx->ner_t2v_lin, w->ner_t2v_w, w->ner_t2v_b, 128, 96, ctx->stream, err_buf, err_cap) != 0) { delete ctx; return nullptr; }
    if (upload_linear(ctx->ner_pre, w->ner_pre_w, nullptr, 1152, 128, ctx->stream, err_buf, err_cap) != 0) { delete ctx; return nullptr; }

    HIP_CHECK(hipMalloc(&ctx->ner_pre_b, 384 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->ner_pre_pad, 1152 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->ner_up_w, 6 * 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&ctx->ner_up_b, 6 * sizeof(float)));
    HIP_CHECK(hipMemcpyAsync(ctx->ner_pre_b, w->ner_pre_b, 384 * sizeof(float), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK(hipMemcpyAsync(ctx->ner_pre_pad, w->ner_pre_pad, 1152 * sizeof(float), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK(hipMemcpyAsync(ctx->ner_up_w, w->ner_up_w, 6 * 128 * sizeof(float), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK(hipMemcpyAsync(ctx->ner_up_b, w->ner_up_b, 6 * sizeof(float), hipMemcpyHostToDevice, ctx->stream));

    HIP_CHECK(hipStreamSynchronize(ctx->stream));
    return ctx;
}

SCI_LG_GPU_API void sci_lg_gpu_destroy(SciLgGpuCtx* ctx) {
    delete ctx;
}

SCI_LG_GPU_API int32_t sci_lg_gpu_run(
    SciLgGpuCtx*     ctx,
    int32_t          use_fp16,
    int32_t          run_main,
    int32_t          run_parser,
    int32_t          run_ner,
    int32_t          gpu_biluo_decode,
    int32_t          n_docs,
    int32_t          total_tokens,
    const uint32_t*  doc_offsets,
    const uint64_t*  feats,
    const int32_t*   row_ids,
    const uint8_t*   is_space,
    SciLgGpuOutputs* out,
    char*            err_buf,
    int32_t          err_cap
) {
    if (!ctx || !out || n_docs <= 0 || total_tokens <= 0) return -1;
    const double t0 = now_ms();

    // Build exact per-doc pad=4 mapping (8 zero rows per doc -> zero cross-doc contamination)
    int32_t P_total = total_tokens + 8 * n_docs;
    if (ctx->ensure_capacity(n_docs, total_tokens, P_total, err_buf, err_cap) != 0) return -1;

    uint32_t cursor = 0;
    for (int32_t d = 0; d < n_docs; ++d) {
        uint32_t s = doc_offsets[d];
        uint32_t e = doc_offsets[d + 1];
        uint32_t L = e - s;
        cursor += 4;
        for (uint32_t j = 0; j < L; ++j) ctx->h_tok_to_pad[s + j] = cursor + j;
        cursor += L + 4;
    }
    std::memcpy(ctx->h_doc_offsets, doc_offsets, size_t(n_docs + 1) * sizeof(uint32_t));
    std::memcpy(ctx->h_feats, feats, size_t(total_tokens) * 6 * sizeof(uint64_t));
    std::memcpy(ctx->h_row_ids, row_ids, size_t(total_tokens) * sizeof(int32_t));
    std::memcpy(ctx->h_is_space, is_space, size_t(total_tokens) * sizeof(uint8_t));

    // H2D (tiny integer arrays!)
    HIP_CHECK_RC(hipMemcpyAsync(ctx->d_doc_offsets, ctx->h_doc_offsets, size_t(n_docs + 1) * sizeof(uint32_t), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK_RC(hipMemcpyAsync(ctx->d_tok_to_pad, ctx->h_tok_to_pad, size_t(total_tokens) * sizeof(uint32_t), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK_RC(hipMemcpyAsync(ctx->d_feats, ctx->h_feats, size_t(total_tokens) * 6 * sizeof(uint64_t), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK_RC(hipMemcpyAsync(ctx->d_row_ids, ctx->h_row_ids, size_t(total_tokens) * sizeof(int32_t), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK_RC(hipMemcpyAsync(ctx->d_is_space, ctx->h_is_space, size_t(total_tokens) * sizeof(uint8_t), hipMemcpyHostToDevice, ctx->stream));
    HIP_CHECK_RC(hipStreamSynchronize(ctx->stream));
    const double t_h2d = now_ms();

    // Dense forward on RX 7900 XTX
    if (run_main) {
        if (ctx->run_t2v(use_fp16, ctx->main_t2v, total_tokens, P_total, err_buf, err_cap) != 0) return -1;
        if (out->tokvecs) {
            HIP_CHECK_RC(hipMemcpyAsync(out->tokvecs, ctx->d_tokvecs, size_t(total_tokens) * 96 * sizeof(float), hipMemcpyDeviceToHost, ctx->stream));
        }
        if (ctx->gemm(use_fp16, total_tokens, ctx->tagger, ctx->d_tokvecs, ctx->d_logits, err_buf, err_cap) != 0) return -1;
        kern_tagger_argmax<<<(total_tokens + 255) / 256, 256, 0, ctx->stream>>>(
            total_tokens, ctx->d_logits, ctx->tagger.b, ctx->d_tags
        );
        if (run_parser) {
            if (ctx->gemm(use_fp16, total_tokens, ctx->parser_t2v, ctx->d_tokvecs, ctx->d_h128, err_buf, err_cap) != 0) return -1;
            kern_add_bias_inplace<<<(size_t(total_tokens) * 128 + 255) / 256, 256, 0, ctx->stream>>>(
                total_tokens, 128, ctx->d_h128, ctx->parser_t2v.b
            );
            if (ctx->gemm(use_fp16, total_tokens, ctx->parser_pre, ctx->d_h128, ctx->d_pcache, err_buf, err_cap) != 0) return -1;
        }
    }
    if (run_ner) {
        if (ctx->run_t2v(use_fp16, ctx->ner_t2v, total_tokens, P_total, err_buf, err_cap) != 0) return -1;
        if (ctx->gemm(use_fp16, total_tokens, ctx->ner_t2v_lin, ctx->d_tokvecs, ctx->d_h128, err_buf, err_cap) != 0) return -1;
        kern_add_bias_inplace<<<(size_t(total_tokens) * 128 + 255) / 256, 256, 0, ctx->stream>>>(
            total_tokens, 128, ctx->d_h128, ctx->ner_t2v_lin.b
        );
        if (ctx->gemm(use_fp16, total_tokens, ctx->ner_pre, ctx->d_h128, ctx->d_ncache, err_buf, err_cap) != 0) return -1;
        if (gpu_biluo_decode) {
            kern_biluo_decode<<<(n_docs + 127) / 128, 128, 0, ctx->stream>>>(
                n_docs, ctx->d_doc_offsets, ctx->d_ncache, ctx->ner_pre_pad, ctx->ner_pre_b,
                ctx->ner_up_w, ctx->ner_up_b, ctx->d_is_space, ctx->d_iob
            );
        }
    }
    HIP_CHECK_RC(hipStreamSynchronize(ctx->stream));
    const double t_dense = now_ms();

    // D2H
    if (run_main && out->tag_ids) {
        HIP_CHECK_RC(hipMemcpyAsync(out->tag_ids, ctx->d_tags, size_t(total_tokens) * sizeof(int32_t), hipMemcpyDeviceToHost, ctx->stream));
    }
    if (run_parser && out->parser_cache) {
        HIP_CHECK_RC(hipMemcpyAsync(out->parser_cache, ctx->d_pcache, size_t(total_tokens) * 3072 * sizeof(float), hipMemcpyDeviceToHost, ctx->stream));
    }
    if (run_ner) {
        if (gpu_biluo_decode && out->ent_iob) {
            HIP_CHECK_RC(hipMemcpyAsync(out->ent_iob, ctx->d_iob, size_t(total_tokens) * sizeof(uint8_t), hipMemcpyDeviceToHost, ctx->stream));
        } else if (!gpu_biluo_decode && out->ner_cache) {
            HIP_CHECK_RC(hipMemcpyAsync(out->ner_cache, ctx->d_ncache, size_t(total_tokens) * 1152 * sizeof(float), hipMemcpyDeviceToHost, ctx->stream));
        }
    }
    HIP_CHECK_RC(hipStreamSynchronize(ctx->stream));
    const double t_d2h = now_ms();

    out->dense_ms    = t_dense - t_h2d;
    out->transfer_ms = (t_h2d - t0) + (t_d2h - t_dense);
    return 0;
}

} // extern "C"
