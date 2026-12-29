// Ordered FP32 inference for both en_core_sci_lg encoders and the tagger.
// Each dot product follows the AVX-512 K order. Build without fast math.
// Contexts share neither mutable device pointers nor the CUDA default stream.
#define SCI_LG_BUILD_CUDA_DLL
#include "sci_lg_cuda.h"
#include "sci_lg_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t rc, const char* op) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
#define CUDA_CHECK(expr) check((expr), #expr)

void message(char* dst, int size, const char* text) {
    if (dst && size > 0) std::snprintf(dst, size, "%s", text);
}

struct CurrentDevice {
    int previous, target;
    explicit CurrentDevice(int id) : target(id) {
        CUDA_CHECK(cudaGetDevice(&previous));
        if (target != previous) CUDA_CHECK(cudaSetDevice(target));
    }
    ~CurrentDevice() {
        if (target != previous) cudaSetDevice(previous);
    }
};

struct Stream {
    cudaStream_t value{};
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};

struct Event {
    cudaEvent_t value{};
    Event() { CUDA_CHECK(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(value, s)); }
    double since(const Event& start) const {
        float elapsed = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start.value, value));
        return elapsed;
    }
};

struct DeviceFree {
    void operator()(void* ptr) const noexcept { cudaFree(ptr); }
};
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Memory {
    std::vector<DevicePtr> blocks;
    template <class T>
    T* alloc(size_t count) {
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        DevicePtr holder(ptr);
        blocks.push_back(std::move(holder));
        return ptr;
    }
    template <class T>
    const T* upload(cudaStream_t stream, const T* source, size_t count) {
        if (!source) throw std::runtime_error("Missing model weights");
        auto* ptr = alloc<T>(count);
        CUDA_CHECK(cudaMemcpyAsync(ptr, source, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return ptr;
    }
    const float* transpose(cudaStream_t stream, const float* src, int n, int k, int out) {
        if (!src) throw std::runtime_error("Missing linear projection");
        std::vector<float> pad(size_t(k) * out, 0.f);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j)
                pad[j * out + i] = src[i * k + j];
        return upload(stream, pad.data(), pad.size());
    }
};

// A token can appear as context in two tiles. Only its owning tile writes it.
constexpr int kHalo = 4;
constexpr int kLimit = 65536;
constexpr int kPad = -2; // never passed through from caller row IDs
struct Features {
    uint64_t part[6];
    int row, dest;
};
struct HashTable {
    const float* e;
    uint32_t seed, rows;
    int col;
};
struct Layer {
    const float* w;
    const float* bias;
    const float* g;
    const float* b;
};
struct Encoder {
    HashTable hashes[6];
    Layer layers[5];
    const float* projected;
    const int8_t* quantized;
    const float* scales;
    int rows;
};
// One thread owns 4 rows by 4 or 6 columns. With a 96-stride source, [prev,current,next]
// are read straight out of the padded state; the 288-wide window is never materialised.
template <int K, int N, int AS, int TILE = 96>
__global__ void ordered(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int m) {
    constexpr int NC = TILE / 16;
    __shared__ __align__(16) float sa[64][12], sb[8][TILE];
    const int tid = threadIdx.x, x = tid % 16, r = tid / 16;
    const int top = blockIdx.y * 64, left = blockIdx.x * TILE;
    float reg[4][NC] = {};
#pragma unroll 1
    for (int start = 0; start < K; start += 8) {
        if (tid < 128) {
            const int row = top + tid / 2;
            const int col = start + (tid % 2) * 4;
            const int off = row * AS + col - (AS == K ? 0 : 96);
            float4 vals = make_float4(0, 0, 0, 0);
            if (row < m && off >= 0 && off + 3 < m * AS) vals = *reinterpret_cast<const float4*>(a + off);
            *reinterpret_cast<float4*>(&sa[tid / 2][(tid % 2) * 4]) = vals;
        }
        if (tid < 8 * TILE / 4) {
            const int br = tid / (TILE / 4), bc = tid % (TILE / 4) * 4;
            *reinterpret_cast<float4*>(&sb[br][bc]) =
                *reinterpret_cast<const float4*>(b + (start + br) * N + left + bc);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float aa[4], bb[NC];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                aa[i] = sa[r + i * 16][k];
#pragma unroll
            for (int j = 0; j < NC; ++j)
                bb[j] = sb[k][x + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    // The last, scalar, column in the original 49-class tagger
                    // is evaluated with separate FP32 multiply and add.
                    if constexpr (N == 64) {
                        if (j == 3 && x == 0)
                            reg[i][j] = __fadd_rn(reg[i][j], __fmul_rn(aa[i], bb[j]));
                        else
                            reg[i][j] = __fmaf_rn(aa[i], bb[j], reg[i][j]);
                    } else
                        reg[i][j] = __fmaf_rn(aa[i], bb[j], reg[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (top + r + 16 * i < m) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                y[(top + r + 16 * i) * N + left + x + 16 * j] = reg[i][j];
        }
}

template <int Tables>
__global__ void gather(const Features* input, Encoder w, float* output, int m) {
    const int row = blockIdx.x * 2 + threadIdx.x / 96;
    if (row >= m) return;
    const int col = threadIdx.x % 96;
    const int table = blockIdx.y;
    float val = 0;
    const auto& f = input[row];
    if (f.row != kPad) {
        if (table < Tables) {
            const auto& tb = w.hashes[table];
            uint32_t h[4];
            scilg::murmurhash3_x86_128_u64(f.part[tb.col], tb.seed, h);
            val = tb.e[(h[0] % tb.rows) * 96 + col];
#pragma unroll
            for (int k = 1; k < 4; ++k)
                val = __fadd_rn(val, tb.e[(h[k] % tb.rows) * 96 + col]);
        } else if (f.row >= 0 && f.row < w.rows) {
            int i = f.row * 96 + col;
            val = w.projected ? w.projected[i] : __fmul_rn(float(w.quantized[i]), w.scales[f.row]);
        }
    }
    output[row * (Tables + 1) * 96 + table * 96 + col] = val;
}

constexpr unsigned mask = 0xffffffffU;
template <bool Initial>
__global__ void norm(const float* x, Layer w, const Features* f, const float* residual, float* y, int m) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    int q = threadIdx.x % 32;
    if (row >= m) return;
    if (Initial && f[row].row == kPad) {
        for (int i = q; i < 96; i += 32)
            y[row * 96 + i] = 0;
        return;
    }
    float best[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int j = (q + 32 * k) * 3;
        const float* p = x + row * 288 + j;
        float v = __fadd_rn(p[0], w.bias[j]);
        for (int i = 1; i < 3; ++i) {
            float t = __fadd_rn(p[i], w.bias[j + i]);
            if (t > v) v = t;
        }
        best[k] = v;
    }
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int i = 0; i < 32; ++i)
            sum = __fadd_rn(sum, __shfl_sync(mask, best[k], i));
    }
    float mu = __fmul_rn(sum, 1.f / 96.f), v = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float d = __fsub_rn(best[k], mu);
        v = __fmaf_rn(d, d, v);
        float next = __shfl_xor_sync(mask, d, 16);
        v = __fmaf_rn(next, next, v);
    }
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        v = __fadd_rn(v, __shfl_xor_sync(mask, v, offset));
    v = __shfl_sync(mask, v, 0);
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(v, 1.f / 96.f), 1e-8f)));
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int i = q + 32 * k;
        float z = __fmul_rn(__fsub_rn(best[k], mu), inv);
        float t = __fmaf_rn(z, w.g[i], w.b[i]);
        if (!Initial) t = __fadd_rn(t, residual[row * 96 + i]);
        y[row * 96 + i] = t;
    }
}

__global__ void classify(const float* scores, const float* bias, const Features* features, int32_t* tags, int n) {
    int r = blockIdx.x * 8 + threadIdx.x / 32;
    int j = threadIdx.x % 32;
    if (r >= n) return;
    int best = j;
    float val = __fadd_rn(scores[r * 64 + j], bias[j]);
    if (j < 17) {
        float s = __fadd_rn(scores[r * 64 + j + 32], bias[j + 32]);
        if (s > val) {
            val = s;
            best = j + 32;
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        float v = __shfl_down_sync(mask, val, offset);
        int b = __shfl_down_sync(mask, best, offset);
        if (v > val || (v == val && b < best)) {
            val = v;
            best = b;
        }
    }
    if (!j && features[r].dest >= 0) tags[features[r].dest] = best;
}

__global__ void compact(const float* states, const Features* feat, float* output, int n) {
    int row = blockIdx.x * 2 + threadIdx.x / 96;
    if (row >= n || feat[row].dest < 0) return;
    int col = threadIdx.x % 96;
    output[feat[row].dest * 96 + col] = states[row * 96 + col];
}

struct Workspace {
    Memory buffers;
    int capacity = 0;
    Features* features = nullptr;
    float *embedding = nullptr, *tmp = nullptr, *state[2] = {};
    int32_t* tags = nullptr;
    void reserve(int n) {
        if (n <= capacity) return;
        capacity = 0;
        buffers.blocks.clear();
        auto cap = std::min(kLimit, (n + 2047) / 2048 * 2048);
        features = buffers.alloc<Features>(cap);
        embedding = buffers.alloc<float>(cap * 672);
        tmp = buffers.alloc<float>(cap * 288);
        for (auto& s : state)
            s = buffers.alloc<float>(cap * 96);
        tags = buffers.alloc<int32_t>(cap);
        capacity = cap;
    }
};
} // namespace

struct SciLgCudaCtx {
    int device = 0;
    Stream stream;
    Event begin, uploaded, computed, done;
    Memory weights;
    Encoder encoders[2]{};
    const float *tag = nullptr, *bias = nullptr;
    Workspace work;
    std::vector<Features> packed;

    explicit SciLgCudaCtx(const SciLgGpuWeights& w) {
        CUDA_CHECK(cudaGetDevice(&device));
        if (w.vectors_rows <= 0 || w.vectors_rows > 4000000 || w.vectors_cols != (w.vectors_proj_i8 ? 96 : 200))
            throw std::runtime_error("Unexpected sci-lg vector dimensions");
        Memory staging;
        const float* raw = nullptr;
        if (!w.vectors_proj_i8) raw = staging.upload(stream, w.vectors, size_t(w.vectors_rows) * 200);
        for (int ner = 0; ner < 2; ++ner) {
            Encoder& dst = encoders[ner];
            int count = ner ? 4 : 6;
            dst.rows = w.vectors_rows;
            if (w.vectors_proj_i8) {
                dst.quantized =
                    weights.upload(stream, ner ? w.vectors_ner_q : w.vectors_main_q, size_t(dst.rows) * 96);
                dst.scales = weights.upload(stream, ner ? w.vectors_ner_s : w.vectors_main_s, dst.rows);
            } else {
                const auto* projection =
                    staging.transpose(stream, ner ? w.ner_t2v_static_w : w.t2v_static_w, 96, 200, 96);
                auto* rows = weights.alloc<float>(size_t(dst.rows) * 96);
                ordered<200, 96, 200>
                    <<<dim3(1, (dst.rows + 63) / 64), 256, 0, stream.value>>>(raw, projection, rows, dst.rows);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                dst.projected = rows;
            }
            for (int i = 0; i < count; ++i) {
                int col = ner ? w.ner_t2v_emb_cols[i] : w.t2v_emb_cols[i];
                int rows = ner ? w.ner_t2v_emb_rows[i] : w.t2v_emb_rows[i];
                if (col < 0 || col >= 6 || rows <= 0) throw std::runtime_error("Invalid hash embedding");
                const float* e = ner ? w.ner_t2v_emb[i] : w.t2v_emb[i];
                dst.hashes[i] = {weights.upload(stream, e, size_t(rows) * 96),
                                 ner ? w.ner_t2v_emb_seeds[i] : w.t2v_emb_seeds[i], uint32_t(rows), col};
            }
            auto layer = [&](int k, const float* matrix, const float* b, const float* g, const float* offset) {
                return Layer{weights.transpose(stream, matrix, 288, k, 288), weights.upload(stream, b, 288),
                             weights.upload(stream, g, 96), weights.upload(stream, offset, 96)};
            };
            dst.layers[0] = layer((count + 1) * 96, ner ? w.ner_t2v_embed_maxout_w : w.t2v_embed_maxout_w,
                                  ner ? w.ner_t2v_embed_maxout_b : w.t2v_embed_maxout_b,
                                  ner ? w.ner_t2v_embed_ln_g : w.t2v_embed_ln_g,
                                  ner ? w.ner_t2v_embed_ln_b : w.t2v_embed_ln_b);
            for (int i = 0; i < 4; ++i) {
                dst.layers[i + 1] = layer(288, ner ? w.ner_t2v_cnn_w[i] : w.t2v_cnn_w[i],
                                          ner ? w.ner_t2v_cnn_b[i] : w.t2v_cnn_b[i],
                                          ner ? w.ner_t2v_cnn_ln_g[i] : w.t2v_cnn_ln_g[i],
                                          ner ? w.ner_t2v_cnn_ln_b[i] : w.t2v_cnn_ln_b[i]);
            }
        }
        tag = weights.transpose(stream, w.tagger_w, 49, 96, 64);
        bias = weights.upload(stream, w.tagger_b, 49);
        packed.reserve(kLimit);
    }

    template <int Tables>
    void infer(int n, int count, int start, float* vectors, int32_t* tags, SciLgTimings& timings) {
        constexpr int Width = (Tables + 1) * 96;
        const auto& w = encoders[Tables == 4];
        auto& a = work;
        a.reserve(n);
        auto s = stream.value;
        begin.record(s);
        CUDA_CHECK(cudaMemcpyAsync(a.features, packed.data(), n * sizeof(Features), cudaMemcpyHostToDevice, s));
        uploaded.record(s);
        gather<Tables><<<dim3((n + 1) / 2, Tables + 1), 192, 0, s>>>(a.features, w, a.embedding, n);
        dim3 grid(3, (n + 63) / 64);
        int groups = (n + 7) / 8;
        ordered<Width, 288, Width><<<grid, 256, 0, s>>>(a.embedding, w.layers[0].w, a.tmp, n);
        norm<true><<<groups, 256, 0, s>>>(a.tmp, w.layers[0], a.features, nullptr, a.state[0], n);
        for (int k = 0; k < 4; ++k) {
            auto& layer = w.layers[k + 1];
            ordered<288, 288, 96><<<grid, 256, 0, s>>>(a.state[k % 2], layer.w, a.tmp, n);
            norm<false><<<groups, 256, 0, s>>>(a.tmp, layer, a.features, a.state[k % 2], a.state[1 - k % 2], n);
        }
        if (tags) {
            ordered<96, 64, 96, 64><<<dim3(1, grid.y), 256, 0, s>>>(a.state[0], tag, a.tmp, n);
            classify<<<groups, 256, 0, s>>>(a.tmp, bias, a.features, a.tags, n);
        }
        // Reuse the now-dead embedding buffer for the unpadded result.
        if (vectors) compact<<<(n + 1) / 2, 192, 0, s>>>(a.state[0], a.features, a.embedding, n);
        CUDA_CHECK(cudaGetLastError());
        computed.record(s);
        if (tags)
            CUDA_CHECK(cudaMemcpyAsync(tags + start, a.tags, count * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        if (vectors)
            CUDA_CHECK(cudaMemcpyAsync(vectors + size_t(start) * 96, a.embedding,
                                       size_t(count) * 96 * sizeof(float), cudaMemcpyDeviceToHost, s));
        done.record(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        timings.dense_ms += computed.since(uploaded);
        timings.h2d_d2h_ms += uploaded.since(begin) + done.since(computed);
    }

    void run(bool ner, const SciLgBatchInput& in, float* vectors, int32_t* tags, SciLgTimings& timing) {
        // Each CNN layer sees one token on either side. Keep four real
        // neighbours across tile cuts and zero-pad only at document boundaries.
        // Halo rows never produce output, even if a single document spans tiles.
        int tile_start = 0;
        auto flush = [&](int end) {
            if (packed.empty()) return;
            int n = static_cast<int>(packed.size());
            if (ner)
                infer<4>(n, end - tile_start, tile_start, vectors, nullptr, timing);
            else
                infer<6>(n, end - tile_start, tile_start, vectors, tags, timing);
            tile_start = end;
            packed.clear();
        };
        packed.clear();
        for (int d = 0; d < in.n_docs; ++d) {
            int start = int(in.doc_offsets[d]), end = int(in.doc_offsets[d + 1]);
            for (int first = start; first < end;) {
                if (packed.size() + 2 * kHalo >= kLimit) flush(first);
                int room = kLimit - int(packed.size()) - 2 * kHalo;
                int last = first + std::min(room, end - first);
                for (int64_t i = int64_t(first) - kHalo; i < int64_t(last) + kHalo; ++i) {
                    auto& row = packed.emplace_back();
                    row.dest = (i >= first && i < last) ? int(i) - tile_start : -1;
                    row.row = kPad;
                    if (i >= start && i < end) {
                        std::memcpy(row.part, in.feats + size_t(i) * 6, sizeof(row.part));
                        row.row = in.row_ids[i] < 0 ? -1 : in.row_ids[i];
                    }
                }
                first = last;
            }
        }
        flush(in.total_tokens);
    }
};

extern "C" {
SCI_LG_CUDA_API SciLgCudaCtx* sci_lg_cuda_create(const SciLgGpuWeights* weights, char* error,
                                                 int32_t capacity) try {
    if (!weights) throw std::invalid_argument("Missing CUDA model");
    return new SciLgCudaCtx(*weights);
} catch (const std::exception& e) {
    message(error, capacity, e.what());
    return nullptr;
}

SCI_LG_CUDA_API void sci_lg_cuda_destroy(SciLgCudaCtx* ctx) {
    if (!ctx) return;
    int device = -1;
    cudaGetDevice(&device);
    if (device != ctx->device) cudaSetDevice(ctx->device);
    const bool restore = (device >= 0 && device != ctx->device);
    delete ctx;
    if (restore) cudaSetDevice(device);
}

SCI_LG_CUDA_API int32_t sci_lg_cuda_encode(SciLgCudaCtx* ctx, int32_t ner, const SciLgBatchInput* in,
                                           float* vectors, int32_t* tags, SciLgTimings* timings, char* error,
                                           int32_t capacity) try {
    if (!ctx || !timings || !in || !in->feats || !in->row_ids || !in->doc_offsets || in->n_docs <= 0 ||
        in->total_tokens < 0 || in->doc_offsets[0] != 0 ||
        in->doc_offsets[in->n_docs] != static_cast<uint32_t>(in->total_tokens) ||
        !std::is_sorted(in->doc_offsets, in->doc_offsets + size_t(in->n_docs) + 1) || (ner ? !vectors : !tags))
        throw std::invalid_argument("Invalid CUDA batch");
    CurrentDevice device(ctx->device);
    try {
        ctx->run(ner != 0, *in, vectors, tags, *timings);
    } catch (...) {
        // The caller may immediately release or reuse host output buffers.
        cudaStreamSynchronize(ctx->stream);
        throw;
    }
    return 0;
} catch (const std::exception& e) {
    message(error, capacity, e.what());
    return -4;
}
}
