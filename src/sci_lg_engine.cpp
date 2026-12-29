#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define SCI_LG_BUILD_DLL
#include "sci_lg_api.h"
#include "sci_lg_cuda.h"
#include "sci_lg_gpu.h"
#include "sci_lg_kernels.hpp"
#include "sci_lg_model.hpp"
#include "sci_lg_tokenizer.hpp"
#include "sci_lg_transitions.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace scilg {

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Persistent low-overhead thread pool with per-thread ScratchArena
class ThreadPool {
public:
    explicit ThreadPool(int32_t n_threads) {
        if (n_threads < 1) n_threads = 1;
        n_threads_ = n_threads;
        arenas_.reserve(n_threads_);
        tok_scratch_.reserve(n_threads_);
        for (int32_t t = 0; t < n_threads_; ++t) {
            auto a = std::make_unique<ScratchArena>();
            a->reserve(8 * 1024 * 1024); // 8 MB pre-allocated per worker
            arenas_.push_back(std::move(a));
            tok_scratch_.push_back(std::make_unique<TokenizerScratch>());
        }
        if (n_threads_ > 1) {
            for (int32_t t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~ThreadPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_start_.notify_all();
            for (auto& th : workers_) th.join();
        }
    }

    int32_t size() const noexcept { return n_threads_; }

    void parallel_for(int32_t n_items, const std::function<void(int32_t, ScratchArena&)>& fn) {
        if (n_items <= 0) return;
        if (n_threads_ == 1 || n_items == 1) {
            for (int32_t i = 0; i < n_items; ++i) {
                arenas_[0]->reset();
                fn(i, *arenas_[0]);
            }
            return;
        }
        next_idx_.store(0, std::memory_order_relaxed);
        n_items_ = n_items;
        fn_ = &fn;
        tok_fn_ = nullptr;
        remaining_.store(n_threads_ - 1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread also works as worker 0
        run_items(0);

        // Wait for worker threads
        std::unique_lock<std::mutex> lk(mu_done_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
    }

    void parallel_for_tok(int32_t n_items, const std::function<void(int32_t, TokenizerScratch&)>& fn) {
        if (n_items <= 0) return;
        if (n_threads_ == 1 || n_items == 1) {
            for (int32_t i = 0; i < n_items; ++i) fn(i, *tok_scratch_[0]);
            return;
        }
        next_idx_.store(0, std::memory_order_relaxed);
        n_items_ = n_items;
        tok_fn_ = &fn;
        fn_ = nullptr;
        remaining_.store(n_threads_ - 1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_start_.notify_all();
        run_items(0);
        std::unique_lock<std::mutex> lk(mu_done_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
    }

    void clear_tok_caches() {
        for (auto& s : tok_scratch_) s->span_cache.clear();
    }

private:
    void run_items(int32_t tid) {
        const int32_t total = n_items_;
        if (fn_) {
            ScratchArena& arena = *arenas_[tid];
            const auto& fn = *fn_;
            while (true) {
                int32_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                arena.reset();
                fn(idx, arena);
            }
        } else if (tok_fn_) {
            TokenizerScratch& ts = *tok_scratch_[tid];
            const auto& fn = *tok_fn_;
            while (true) {
                int32_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                fn(idx, ts);
            }
        }
    }

    void worker_loop(int32_t tid) {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
            }
            run_items(tid);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_done_);
                cv_done_.notify_one();
            }
        }
    }

    int32_t n_threads_ = 1;
    std::vector<std::unique_ptr<ScratchArena>> arenas_;
    std::vector<std::unique_ptr<TokenizerScratch>> tok_scratch_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex mu_done_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int32_t> next_idx_{0};
    std::atomic<int32_t> remaining_{0};
    int32_t n_items_ = 0;
    const std::function<void(int32_t, ScratchArena&)>* fn_ = nullptr;
    const std::function<void(int32_t, TokenizerScratch&)>* tok_fn_ = nullptr;
};

static SciLgGpuWeights gpu_weights(const ModelData& m) {
    SciLgGpuWeights gw{};
    for (int i = 0; i < 6; ++i) {
        gw.t2v_emb[i]       = m.t2v_main.tables[i].E;
        gw.t2v_emb_rows[i]  = m.t2v_main.tables[i].rows;
        gw.t2v_emb_cols[i]  = m.t2v_main.tables[i].col;
        gw.t2v_emb_seeds[i] = m.t2v_main.tables[i].seed;
    }
    gw.t2v_static_w       = m.t2v_main.static_w_f32.W_raw;
    gw.t2v_embed_maxout_w = m.t2v_main.embed_maxout_f32.W_raw;
    gw.t2v_embed_maxout_b = m.t2v_main.embed_maxout_f32.b;
    gw.t2v_embed_ln_g     = m.t2v_main.embed_ln_g;
    gw.t2v_embed_ln_b     = m.t2v_main.embed_ln_b;
    for (int i = 0; i < 4; ++i) {
        gw.t2v_cnn_w[i]    = m.t2v_main.cnn_f32[i].W_raw;
        gw.t2v_cnn_b[i]    = m.t2v_main.cnn_f32[i].b;
        gw.t2v_cnn_ln_g[i] = m.t2v_main.cnn_ln_g[i];
        gw.t2v_cnn_ln_b[i] = m.t2v_main.cnn_ln_b[i];
    }
    gw.tagger_w     = m.tagger_f32.W_raw;
    gw.tagger_b     = m.tagger_f32.b;
    gw.parser_t2v_w = m.parser_t2v_f32.W_raw;
    gw.parser_t2v_b = m.parser_t2v_f32.b;
    gw.parser_pre_w = m.parser_pre_f32.W_raw;

    for (int i = 0; i < 4; ++i) {
        gw.ner_t2v_emb[i]       = m.t2v_ner.tables[i].E;
        gw.ner_t2v_emb_rows[i]  = m.t2v_ner.tables[i].rows;
        gw.ner_t2v_emb_cols[i]  = m.t2v_ner.tables[i].col;
        gw.ner_t2v_emb_seeds[i] = m.t2v_ner.tables[i].seed;
    }
    gw.ner_t2v_static_w       = m.t2v_ner.static_w_f32.W_raw;
    gw.ner_t2v_embed_maxout_w = m.t2v_ner.embed_maxout_f32.W_raw;
    gw.ner_t2v_embed_maxout_b = m.t2v_ner.embed_maxout_f32.b;
    gw.ner_t2v_embed_ln_g     = m.t2v_ner.embed_ln_g;
    gw.ner_t2v_embed_ln_b     = m.t2v_ner.embed_ln_b;
    for (int i = 0; i < 4; ++i) {
        gw.ner_t2v_cnn_w[i]    = m.t2v_ner.cnn_f32[i].W_raw;
        gw.ner_t2v_cnn_b[i]    = m.t2v_ner.cnn_f32[i].b;
        gw.ner_t2v_cnn_ln_g[i] = m.t2v_ner.cnn_ln_g[i];
        gw.ner_t2v_cnn_ln_b[i] = m.t2v_ner.cnn_ln_b[i];
    }
    gw.ner_t2v_w   = m.ner_t2v_f32.W_raw;
    gw.ner_t2v_b   = m.ner_t2v_f32.b;
    gw.ner_pre_w   = m.ner_pre_f32.W_raw;
    gw.ner_pre_b   = m.ner_pre_b;
    gw.ner_pre_pad = m.ner_pre_pad;
    gw.ner_up_w    = m.ner_up_f32.W_raw;
    gw.ner_up_b    = m.ner_up_f32.b;
    gw.vectors         = m.vectors;
    gw.vectors_rows    = m.vectors_rows;
    gw.vectors_cols    = m.vectors_cols;
    gw.vectors_proj_i8 = m.vectors_proj_i8 ? 1 : 0;
    gw.vectors_main_q  = m.vectors_main_q;
    gw.vectors_main_s  = m.vectors_main_s;
    gw.vectors_ner_q   = m.vectors_ner_q;
    gw.vectors_ner_s   = m.vectors_ner_s;
    return gw;
}

struct CudaBindings {
    HMODULE dll = nullptr;
    SciLgCudaCtx* ctx = nullptr;
    decltype(&sci_lg_cuda_destroy) destroy = nullptr;
    decltype(&sci_lg_cuda_encode) encode = nullptr;

    ~CudaBindings() {
        if (ctx) destroy(ctx);
        if (dll) FreeLibrary(dll);
    }

    bool init(const ModelData& model, std::string& err) {
        // Only accept the companion next to this CPU library. No PATH changes
        // or toolkit DLLs are needed when the CUDA runtime is statically linked.
        HMODULE self = nullptr;
        std::wstring path(32768, L'\0');
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&sci_lg_create), &self)) {
            err = "Cannot locate sci_lg_cpu.dll";
            return false;
        }
        DWORD len = GetModuleFileNameW(self, path.data(), static_cast<DWORD>(path.size()));
        if (!len || len >= path.size()) { err = "Invalid CPU DLL path"; return false; }
        path.resize(len);
        const auto slash = path.find_last_of(L"\\/");
        if (slash == std::wstring::npos) { err = "Missing CPU DLL directory"; return false; }
        path.resize(slash + 1);
        path += L"sci_lg_cuda.dll";
        dll = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                   LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) {
            err = "Cannot load sci_lg_cuda.dll (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        const auto create = reinterpret_cast<decltype(&sci_lg_cuda_create)>(GetProcAddress(dll, "sci_lg_cuda_create"));
        destroy = reinterpret_cast<decltype(destroy)>(GetProcAddress(dll, "sci_lg_cuda_destroy"));
        encode = reinterpret_cast<decltype(encode)>(GetProcAddress(dll, "sci_lg_cuda_encode"));
        if (!create || !destroy || !encode) {
            err = "Incompatible sci_lg_cuda.dll";
            return false;
        }
        auto weights = gpu_weights(model);
        char msg[512]{};
        ctx = create(&weights, msg, sizeof(msg));
        if (!ctx) err = msg;
        return ctx != nullptr;
    }
};

// Dynamic GPU DLL loader
struct GpuBindings {
    HMODULE dll = nullptr;
    std::vector<DLL_DIRECTORY_COOKIE> dll_cookies;
    using CreateFn  = SciLgGpuCtx* (*)(const SciLgGpuWeights*, char*, int32_t);
    using DestroyFn = void (*)(SciLgGpuCtx*);
    using RunFn     = int32_t (*)(SciLgGpuCtx*, int32_t, int32_t, int32_t, int32_t, int32_t,
                                  int32_t, int32_t, const uint32_t*, const uint64_t*,
                                  const int32_t*, const uint8_t*, SciLgGpuOutputs*, char*, int32_t);
    CreateFn  create_fn  = nullptr;
    DestroyFn destroy_fn = nullptr;
    RunFn     run_fn     = nullptr;
    SciLgGpuCtx* ctx = nullptr;

    ~GpuBindings() {
        if (ctx && destroy_fn) destroy_fn(ctx);
        if (dll) FreeLibrary(dll);
        for (auto c : dll_cookies) {
            if (c) RemoveDllDirectory(c);
        }
    }

    static bool dir_exists_w(const std::wstring& p) {
        DWORD attr = GetFileAttributesW(p.c_str());
        return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
    }

    void add_search_dir(const std::wstring& dir) {
        if (dir.empty() || !dir_exists_w(dir)) return;
        DLL_DIRECTORY_COOKIE c = AddDllDirectory(dir.c_str());
        if (c) dll_cookies.push_back(c);
    }

    bool init(const ModelData& m, std::string& err) {
        // Look next to sci_lg_cpu.dll first
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&sci_lg_create), &self);
        wchar_t path_buf[MAX_PATH]{};
        GetModuleFileNameW(self, path_buf, MAX_PATH);
        std::wstring dir(path_buf);
        size_t sl = dir.find_last_of(L"\\/");
        std::wstring self_dir = (sl != std::wstring::npos ? dir.substr(0, sl) : L"");
        std::wstring gpu_dll = (sl != std::wstring::npos ? dir.substr(0, sl + 1) : L"") + L"sci_lg_gpu.dll";

        // Auto-discover AMD ROCm bin directories so users never need to edit PATH manually
        auto push_env_bin = [&](const wchar_t* name) {
            wchar_t ebuf[MAX_PATH]{};
            DWORD n = GetEnvironmentVariableW(name, ebuf, MAX_PATH);
            if (n > 0 && n < MAX_PATH) {
                std::wstring base(ebuf, n);
                while (!base.empty() && (base.back() == L'\\' || base.back() == L'/')) base.pop_back();
                add_search_dir(base + L"\\bin");
            }
        };
        push_env_bin(L"ROCM_PATH");
        push_env_bin(L"HIP_PATH");

        // Enumerate C:\Program Files\AMD\ROCm\* descending (prefer newest version, e.g. 7.1)
        WIN32_FIND_DATAW fd{};
        HANDLE hFind = FindFirstFileW(L"C:\\Program Files\\AMD\\ROCm\\*", &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            std::vector<std::wstring> versions;
            do {
                if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                    fd.cFileName[0] != L'.') {
                    versions.emplace_back(fd.cFileName);
                }
            } while (FindNextFileW(hFind, &fd));
            FindClose(hFind);
            std::sort(versions.begin(), versions.end(), std::greater<std::wstring>());
            for (const auto& v : versions) {
                add_search_dir(L"C:\\Program Files\\AMD\\ROCm\\" + v + L"\\bin");
            }
        }
        add_search_dir(self_dir);

        dll = LoadLibraryExW(
            gpu_dll.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
            LOAD_LIBRARY_SEARCH_USER_DIRS |
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        );
        if (!dll) {
            dll = LoadLibraryW(gpu_dll.c_str());
        }
        if (!dll) {
            err = "Could not load sci_lg_gpu.dll (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        create_fn  = reinterpret_cast<CreateFn>(GetProcAddress(dll, "sci_lg_gpu_create"));
        destroy_fn = reinterpret_cast<DestroyFn>(GetProcAddress(dll, "sci_lg_gpu_destroy"));
        run_fn     = reinterpret_cast<RunFn>(GetProcAddress(dll, "sci_lg_gpu_run"));
        if (!create_fn || !destroy_fn || !run_fn) {
            err = "Missing exports in sci_lg_gpu.dll";
            return false;
        }

        const auto gw = gpu_weights(m);
        char ebuf[512]{};
        ctx = create_fn(&gw, ebuf, sizeof(ebuf));
        if (!ctx) {
            err = std::string("sci_lg_gpu_create failed: ") + ebuf;
            return false;
        }
        return true;
    }
};

} // namespace scilg

struct SciLgEngine {
    scilg::ModelData model;
    std::unique_ptr<scilg::ThreadPool> pool;
    std::unique_ptr<scilg::GpuBindings> gpu;
    std::unique_ptr<scilg::CudaBindings> cuda;
    std::string cuda_error = "GPU initialization disabled";
    std::unique_ptr<scilg::Pcre2RegexSet, void(*)(scilg::Pcre2RegexSet*)> pcre2_rx{nullptr, scilg::destroy_pcre2_regex_set};
    // Reusable GPU staging buffers (avoids 1.2 GB std::vector zero-fill per call!)
    scilg::ScratchArena gpu_pcache_buf;
    scilg::ScratchArena gpu_ncache_buf;
    std::unordered_map<uint64_t, std::string> ar_lemma_map;
    std::string last_error;
};

extern "C" {

SCI_LG_API SciLgEngine* sci_lg_create(
    const char* model_bin_path,
    const char* vectors_path,
    const char* idx_path,
    int32_t     n_threads,
    int32_t     enable_gpu
) {
    auto* eng = new SciLgEngine();
    if (!eng->model.load(model_bin_path, vectors_path, idx_path, eng->last_error)) {
        // Keep returning nullptr on fatal load failure
        delete eng;
        return nullptr;
    }
    eng->pool = std::make_unique<scilg::ThreadPool>(n_threads > 0 ? n_threads : 8);
    if (eng->model.tok.loaded) {
        std::string rerr;
        auto* rx = scilg::create_pcre2_regex_set(eng->model.tok, rerr);
        if (rx) {
            eng->pcre2_rx.reset(rx);
        } else {
            eng->last_error = rerr;
        }
    }
    for (const auto& r : eng->model.ar_rules_1_all) {
        if (r.has_lemma && r.out_lemma_sid >= 0 && size_t(r.out_lemma_sid) < eng->model.lemma_strings.size()) {
            eng->ar_lemma_map[r.out_lemma_hash] = eng->model.lemma_strings[r.out_lemma_sid];
        }
    }
    for (const auto& r : eng->model.ar_rules_2) {
        if (r.has_lemma && r.out_lemma_sid >= 0 && size_t(r.out_lemma_sid) < eng->model.lemma_strings.size()) {
            eng->ar_lemma_map[r.out_lemma_hash] = eng->model.lemma_strings[r.out_lemma_sid];
        }
    }
    if (enable_gpu) {
        auto g = std::make_unique<scilg::GpuBindings>();
        std::string gerr;
        if (g->init(eng->model, gerr)) eng->gpu = std::move(g);
        auto cuda = std::make_unique<scilg::CudaBindings>();
        eng->cuda_error.clear();
        if (cuda->init(eng->model, eng->cuda_error)) eng->cuda = std::move(cuda);
        if (!eng->gpu && !eng->cuda) eng->last_error = gerr + " / " + eng->cuda_error;
    }
    return eng;
}

SCI_LG_API void sci_lg_destroy(SciLgEngine* engine) {
    delete engine;
}

SCI_LG_API int32_t sci_lg_has_gpu(const SciLgEngine* engine) {
    return (engine && engine->gpu && engine->gpu->ctx) ? 1 : 0;
}

SCI_LG_API int32_t sci_lg_has_cuda(const SciLgEngine* engine) {
    return (engine && engine->cuda && engine->cuda->ctx) ? 1 : 0;
}

SCI_LG_API int32_t sci_lg_has_tokenizer(const SciLgEngine* engine) {
    return (engine && engine->model.tok.loaded) ? 1 : 0;
}

SCI_LG_API int32_t sci_lg_tokenize_batch(
    SciLgEngine*       engine,
    int32_t            tok_mode,
    int32_t            use_cache,
    int32_t            n_docs,
    const char* const* texts,
    const uint32_t*    text_lens,
    uint32_t*          out_doc_offsets,
    SciLgTokenSpan*    out_tokens,
    int32_t            token_cap,
    int32_t*           out_total_tokens
) {
    if (!engine || !engine->model.tok.loaded || n_docs < 0) return -1;
    if (!use_cache) engine->pool->clear_tok_caches();
    if (n_docs == 0) {
        if (out_doc_offsets) out_doc_offsets[0] = 0;
        if (out_total_tokens) *out_total_tokens = 0;
        return 0;
    }
    std::vector<std::vector<scilg::TokenizedToken>> per_doc(n_docs);
    engine->pool->parallel_for_tok(n_docs, [&](int32_t d, scilg::TokenizerScratch& ts) {
        const char* s = texts[d] ? texts[d] : "";
        size_t l = text_lens ? text_lens[d] : std::strlen(s);
        scilg::tokenize_doc_native(engine->model, engine->pcre2_rx.get(),
                                   tok_mode, use_cache != 0, s, l, ts, per_doc[d]);
    });
    uint32_t cur = 0;
    if (out_doc_offsets) out_doc_offsets[0] = 0;
    for (int32_t d = 0; d < n_docs; ++d) {
        cur += static_cast<uint32_t>(per_doc[d].size());
        if (out_doc_offsets) out_doc_offsets[d + 1] = cur;
    }
    if (out_total_tokens) *out_total_tokens = static_cast<int32_t>(cur);
    if (out_tokens) {
        if (static_cast<int32_t>(cur) > token_cap) return -2;
        uint32_t off = 0;
        for (int32_t d = 0; d < n_docs; ++d) {
            for (const auto& t : per_doc[d]) {
                out_tokens[off++] = SciLgTokenSpan{
                    t.byte_start, t.byte_end,
                    t.orth_h, t.norm_h, t.prefix_h, t.suffix_h, t.shape_h, t.lower_h,
                    t.spacy, t.is_space, t.row_id
                };
            }
        }
    }
    return 0;
}

SCI_LG_API int32_t sci_lg_run_texts(
    SciLgEngine*       engine,
    int32_t            tok_mode,
    int32_t            use_cache,
    int32_t            backend,
    int32_t            pipeline,
    int32_t            n_docs,
    const char* const* texts,
    const uint32_t*    text_lens,
    SciLgTextResult*   out_res
) {
    if (!engine || !out_res || !engine->model.tok.loaded || n_docs < 0) return -1;
    std::memset(out_res, 0, sizeof(*out_res));
    if (backend == SCI_LG_BACKEND_CUDA_FP32 && !engine->cuda) {
        engine->last_error = engine->cuda_error;
        return -2;
    }
    out_res->n_docs = n_docs;
    if (n_docs == 0) {
        out_res->doc_offsets = new uint32_t[1]{0};
        return 0;
    }
    if (tok_mode == SCI_LG_TOK_PCRE2 && !engine->pcre2_rx) {
        engine->last_error = "PCRE2 regex set not compiled";
        return -3;
    }
    if (!use_cache) engine->pool->clear_tok_caches();

    const double t0 = scilg::now_ms();
    std::vector<std::vector<scilg::TokenizedToken>> per_doc(n_docs);
    engine->pool->parallel_for_tok(n_docs, [&](int32_t d, scilg::TokenizerScratch& ts) {
        const char* s = texts[d] ? texts[d] : "";
        size_t l = text_lens ? text_lens[d] : std::strlen(s);
        scilg::tokenize_doc_native(engine->model, engine->pcre2_rx.get(),
                                   tok_mode, use_cache != 0, s, l, ts, per_doc[d]);
    });

    uint32_t* doc_offsets = new uint32_t[size_t(n_docs) + 1];
    doc_offsets[0] = 0;
    uint32_t total = 0;
    for (int32_t d = 0; d < n_docs; ++d) {
        total += static_cast<uint32_t>(per_doc[d].size());
        doc_offsets[d + 1] = total;
    }

    out_res->total_tokens = static_cast<int32_t>(total);
    out_res->doc_offsets  = doc_offsets;
    out_res->byte_starts  = new uint32_t[total ? total : 1]();
    out_res->byte_ends    = new uint32_t[total ? total : 1]();
    out_res->feats        = new uint64_t[total ? size_t(total) * 6 : 6]();
    out_res->orths        = new uint64_t[total ? total : 1]();
    out_res->lowers       = new uint64_t[total ? total : 1]();
    out_res->row_ids      = new int32_t[total ? total : 1]();
    out_res->is_space     = new uint8_t[total ? total : 1]();
    out_res->tag_ids      = new int32_t[total ? total : 1]();
    out_res->pos_ids      = new int32_t[total ? total : 1]();
    out_res->morph_ids    = new int32_t[total ? total : 1]();
    out_res->heads        = new int32_t[total ? total : 1]();
    out_res->dep_ids      = new int32_t[total ? total : 1]();
    out_res->sent_starts  = new int8_t[total ? total : 1]();
    out_res->ent_iob      = new uint8_t[total ? total : 1]();
    out_res->lemma_hashes = new uint64_t[total ? total : 1]();

    uint32_t k = 0;
    for (int32_t d = 0; d < n_docs; ++d) {
        for (const auto& t : per_doc[d]) {
            out_res->byte_starts[k] = t.byte_start;
            out_res->byte_ends[k]   = t.byte_end;
            out_res->orths[k]       = t.orth_h;
            out_res->lowers[k]      = t.lower_h;
            out_res->row_ids[k]     = t.row_id;
            out_res->is_space[k]    = t.is_space;
            uint64_t* f = out_res->feats + size_t(k) * 6;
            f[0] = t.norm_h;
            f[1] = t.prefix_h;
            f[2] = t.suffix_h;
            f[3] = t.shape_h;
            f[4] = t.spacy;
            f[5] = t.is_space;
            ++k;
        }
    }
    const double t_tok = scilg::now_ms();
    out_res->tok_ms = t_tok - t0;

    if (total > 0) {
        SciLgBatchInput bi{};
        bi.n_docs       = n_docs;
        bi.total_tokens = static_cast<int32_t>(total);
        bi.doc_offsets  = out_res->doc_offsets;
        bi.feats        = out_res->feats;
        bi.orths        = out_res->orths;
        bi.lowers       = out_res->lowers;
        bi.row_ids      = out_res->row_ids;
        bi.is_space     = out_res->is_space;

        SciLgBatchOutput bo{};
        bo.tag_ids      = out_res->tag_ids;
        bo.pos_ids      = out_res->pos_ids;
        bo.morph_ids    = out_res->morph_ids;
        bo.heads        = out_res->heads;
        bo.dep_ids      = out_res->dep_ids;
        bo.sent_starts  = out_res->sent_starts;
        bo.ent_iob      = out_res->ent_iob;
        bo.lemma_hashes = out_res->lemma_hashes;

        int32_t rc = sci_lg_run_batch(engine, backend, pipeline, &bi, &bo, &out_res->infer_timings);
        if (rc != 0) {
            sci_lg_free_text_result(out_res);
            return rc;
        }
    }
    out_res->infer_ms = scilg::now_ms() - t_tok;
    return 0;
}

SCI_LG_API void sci_lg_free_text_result(SciLgTextResult* res) {
    if (!res) return;
    delete[] res->doc_offsets;
    delete[] res->byte_starts;
    delete[] res->byte_ends;
    delete[] res->feats;
    delete[] res->orths;
    delete[] res->lowers;
    delete[] res->row_ids;
    delete[] res->is_space;
    delete[] res->tag_ids;
    delete[] res->pos_ids;
    delete[] res->morph_ids;
    delete[] res->heads;
    delete[] res->dep_ids;
    delete[] res->sent_starts;
    delete[] res->ent_iob;
    delete[] res->lemma_hashes;
    std::memset(res, 0, sizeof(*res));
}

SCI_LG_API const char* sci_lg_get_label(const SciLgEngine* engine, int32_t kind, uint64_t id_or_hash) {
    if (!engine) return "";
    const auto& m = engine->model;
    switch (kind) {
        case 0: return (id_or_hash < m.tag_labels.size()) ? m.tag_labels[id_or_hash].c_str() : "";
        case 1: return (id_or_hash < m.pos_labels.size()) ? m.pos_labels[id_or_hash].c_str() : "";
        case 2: return (id_or_hash < m.morph_labels.size()) ? m.morph_labels[id_or_hash].c_str() : "";
        case 3: return (id_or_hash < m.dep_labels.size()) ? m.dep_labels[id_or_hash].c_str() : "";
        case 4: {
            auto it = engine->ar_lemma_map.find(id_or_hash);
            return (it != engine->ar_lemma_map.end()) ? it->second.c_str() : "";
        }
        default: return "";
    }
}

SCI_LG_API const char* sci_lg_last_error(const SciLgEngine* engine) {
    return engine ? engine->last_error.c_str() : "";
}

SCI_LG_API int32_t sci_lg_run_batch(
    SciLgEngine*            engine,
    int32_t                 backend,
    int32_t                 pipeline,
    const SciLgBatchInput*  in,
    SciLgBatchOutput*       out,
    SciLgTimings*           timings
) {
    if (!engine || !in || !out) return -1;
    const double t_start = scilg::now_ms();
    const int32_t n_docs = in->n_docs;
    const int32_t total  = in->total_tokens;
    if (backend < SCI_LG_BACKEND_CPU_FP32 || backend > SCI_LG_BACKEND_CUDA_FP32 ||
        pipeline < SCI_LG_PIPE_FULL || pipeline > SCI_LG_PIPE_TAG_ONLY) {
        engine->last_error = "Unknown backend or pipeline";
        return -1;
    }
    const bool use_cuda = (backend == SCI_LG_BACKEND_CUDA_FP32);
    if (use_cuda && !engine->cuda) {
        engine->last_error = engine->cuda_error;
        return -2;
    }
    if (n_docs < 0 || total < 0 || (total > 0 && (n_docs == 0 || !in->doc_offsets || !in->feats ||
        (!in->row_ids && !in->orths) || (!in->lowers && pipeline != SCI_LG_PIPE_NER_ONLY) ||
        in->doc_offsets[0] || in->doc_offsets[n_docs] != static_cast<uint32_t>(total) ||
        !std::is_sorted(in->doc_offsets, in->doc_offsets + size_t(n_docs) + 1)))) {
        engine->last_error = "Invalid batch offsets or missing features";
        return -1;
    }
    if (total == 0) {
        if (timings) *timings = {};
        return 0;
    }

    const bool run_main   = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_SYNTAX ||
                             pipeline == SCI_LG_PIPE_TAG_ONLY);
    const bool run_parser = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_SYNTAX);
    const bool run_ner    = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_NER_ONLY);

    // Prepare row_ids and is_space if caller omitted them
    std::vector<int32_t> local_row_ids;
    const int32_t* row_ids = in->row_ids;
    if (!row_ids) {
        local_row_ids.resize(total);
        for (int32_t i = 0; i < total; ++i) local_row_ids[i] = engine->model.lookup_row(in->orths[i]);
        row_ids = local_row_ids.data();
    }
    std::vector<uint8_t> local_is_space;
    const uint8_t* is_space = in->is_space;
    if (!is_space) {
        local_is_space.resize(total);
        for (int32_t i = 0; i < total; ++i) local_is_space[i] = static_cast<uint8_t>(in->feats[size_t(i) * 6 + 5] != 0);
        is_space = local_is_space.data();
    }

    const bool use_gpu = (backend == SCI_LG_BACKEND_GPU_FP32 || backend == SCI_LG_BACKEND_GPU_FP16);
    if (use_gpu) {
        if (!engine->gpu || !engine->gpu->ctx) {
            engine->last_error = "GPU backend requested but not initialized";
            return -2;
        }
        const int32_t use_fp16 = (backend == SCI_LG_BACKEND_GPU_FP16) ? 1 : 0;
        const int32_t gpu_biluo = (run_ner && !run_parser) ? 1 : 0;

        float* parser_cache_ptr = nullptr;
        float* ner_cache_ptr = nullptr;
        std::vector<int32_t> tmp_tags;
        std::vector<int8_t> tmp_sents;
        std::vector<int32_t> tmp_heads;
        std::vector<int32_t> tmp_deps;
        std::vector<int32_t> tmp_pos;
        std::vector<int32_t> tmp_morph;
        std::vector<uint64_t> tmp_lemma;

        SciLgGpuOutputs go{};
        if (run_main) {
            if (out->tokvecs) go.tokvecs = out->tokvecs;
            if (out->tag_ids) go.tag_ids = out->tag_ids;
            else { tmp_tags.resize(total); go.tag_ids = tmp_tags.data(); }
        }
        if (run_parser) {
            engine->gpu_pcache_buf.reset();
            parser_cache_ptr = engine->gpu_pcache_buf.alloc<float>(size_t(total) * 3072);
            go.parser_cache = parser_cache_ptr;
        }
        if (run_ner) {
            if (gpu_biluo) {
                if (out->ent_iob) go.ent_iob = out->ent_iob;
            } else {
                engine->gpu_ncache_buf.reset();
                ner_cache_ptr = engine->gpu_ncache_buf.alloc<float>(size_t(total) * 1152);
                go.ner_cache = ner_cache_ptr;
            }
        }

        char ebuf[512]{};
        int32_t rc = engine->gpu->run_fn(
            engine->gpu->ctx, use_fp16,
            run_main ? 1 : 0, run_parser ? 1 : 0, run_ner ? 1 : 0, gpu_biluo,
            n_docs, total, in->doc_offsets, in->feats, row_ids, is_space,
            &go, ebuf, sizeof(ebuf)
        );
        if (rc != 0) {
            engine->last_error = std::string("GPU run failed: ") + ebuf;
            return rc;
        }

        const double t_trans0 = scilg::now_ms();
        if (run_main) {
            if (!out->heads && run_parser) { tmp_heads.resize(total); }
            if (!out->dep_ids && run_parser) { tmp_deps.resize(total); }
            if (!out->sent_starts && run_parser) { tmp_sents.resize(total); }
            if (!out->pos_ids) { tmp_pos.resize(total); }
            if (!out->morph_ids) { tmp_morph.resize(total); }
            if (!out->lemma_hashes) { tmp_lemma.resize(total); }
            int32_t* p_tags  = out->tag_ids      ? out->tag_ids      : tmp_tags.data();
            int32_t* p_pos   = out->pos_ids      ? out->pos_ids      : tmp_pos.data();
            int32_t* p_morph = out->morph_ids    ? out->morph_ids    : tmp_morph.data();
            uint64_t* p_lem  = out->lemma_hashes ? out->lemma_hashes : tmp_lemma.data();
            int32_t* p_heads = out->heads        ? out->heads        : tmp_heads.data();
            int32_t* p_deps  = out->dep_ids      ? out->dep_ids      : tmp_deps.data();
            int8_t*  p_sents = out->sent_starts  ? out->sent_starts  : tmp_sents.data();

            engine->pool->parallel_for(n_docs, [&](int32_t d, scilg::ScratchArena& arena) {
                uint32_t s = in->doc_offsets[d];
                uint32_t e = in->doc_offsets[d + 1];
                int32_t L = static_cast<int32_t>(e - s);
                if (L <= 0) return;

                scilg::run_attribute_ruler(engine->model, L, in->lowers + s, is_space + s,
                                           p_tags + s, p_pos + s, p_morph + s, p_lem + s, arena);

                if (!run_parser) return;
                // Assemble [pad | doc_cache] into thread-local arena
                float* doc_pcache = arena.alloc<float>(size_t(L + 1) * 3072);
                std::memcpy(doc_pcache, engine->model.parser_pre_pad, 3072 * sizeof(float));
                std::memcpy(doc_pcache + 3072, parser_cache_ptr + size_t(s) * 3072, size_t(L) * 3072 * sizeof(float));
                scilg::run_parser_decode(engine->model, L, doc_pcache, is_space + s,
                                         p_heads + s, p_deps + s, p_sents + s, arena);

                if (run_ner && !gpu_biluo && out->ent_iob) {
                    float* doc_ncache = arena.alloc<float>(size_t(L + 1) * 1152);
                    std::memcpy(doc_ncache, engine->model.ner_pre_pad, 1152 * sizeof(float));
                    std::memcpy(doc_ncache + 1152, ner_cache_ptr + size_t(s) * 1152, size_t(L) * 1152 * sizeof(float));
                    scilg::run_ner_decode(engine->model, L, doc_ncache, p_sents + s, is_space + s,
                                          out->ent_iob + s, arena);
                }
            });
        }
        const double t_end = scilg::now_ms();
        if (timings) {
            timings->total_ms      = t_end - t_start;
            timings->dense_ms      = go.dense_ms;
            timings->h2d_d2h_ms    = go.transfer_ms;
            timings->transition_ms = t_end - t_trans0;
        }
        return 0;
    }

    // CUDA runs the dense encoders and tagger. Transfer the narrow 96-wide
    // vectors only for decoding or explicit caller output. Tag-only normally
    // copies back just one int32 per token. Decoder caches stay per worker.
    std::vector<float> parser_input, ner_input;
    std::vector<int32_t> cuda_tags;
    float* main_vectors = out->tokvecs;
    int32_t* tag_ids = out->tag_ids;
    SciLgTimings gpu_times{};
    if (use_cuda) {
        auto view = *in;
        view.row_ids = row_ids;
        auto encode = [&](bool ner, float* vecs, int32_t* tags) {
            char error[512]{};
            int rc = engine->cuda->encode(engine->cuda->ctx, ner, &view, vecs, tags,
                                          &gpu_times, error, sizeof(error));
            if (rc != 0) engine->last_error = error;
            return rc;
        };
        if (run_main) {
            if (!tag_ids) {
                cuda_tags.resize(total);
                tag_ids = cuda_tags.data();
            }
            if (run_parser && !main_vectors) {
                parser_input.resize(size_t(total) * 96);
                main_vectors = parser_input.data();
            }
            if (int rc = encode(false, main_vectors, tag_ids)) return rc;
        }
        if (run_ner) {
            ner_input.resize(size_t(total) * 96);
            if (int rc = encode(true, ner_input.data(), nullptr)) return rc;
        }
    }

    // Shared CPU stages
    const bool i8_t2v  = (backend == SCI_LG_BACKEND_CPU_INT8_ALL || backend == SCI_LG_BACKEND_CPU_INT8_MIXED);
    const bool i8_head = (backend == SCI_LG_BACKEND_CPU_INT8_ALL);

    std::atomic<int64_t> dense_us{0};
    std::atomic<int64_t> trans_us{0};

    engine->pool->parallel_for(n_docs, [&](int32_t d, scilg::ScratchArena& arena) {
        uint32_t s = in->doc_offsets[d];
        uint32_t e = in->doc_offsets[d + 1];
        int32_t L = static_cast<int32_t>(e - s);
        if (L <= 0) return;

        int64_t local_dense_us = 0;
        int64_t local_trans_us = 0;
        int8_t* doc_sents = nullptr;

        if (run_main) {
            auto t0 = std::chrono::steady_clock::now();
            float* tokvecs = main_vectors ? main_vectors + size_t(s) * 96 : nullptr;
            int32_t* tags = tag_ids ? tag_ids + s : arena.alloc<int32_t>(L);
            if (!use_cuda) {
                if (!tokvecs) tokvecs = arena.alloc<float>(size_t(L) * 96);
                scilg::run_tok2vec_doc(engine->model, engine->model.t2v_main, i8_t2v, L,
                                       in->feats + size_t(s) * 6, row_ids + s, tokvecs, arena);
                scilg::run_tagger(engine->model, i8_head, L, tokvecs, tags, arena);
            }
            auto t1 = std::chrono::steady_clock::now();
            local_dense_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

            int32_t* pos = out->pos_ids ? (out->pos_ids + s) : arena.alloc<int32_t>(L);
            int32_t* morph = out->morph_ids ? (out->morph_ids + s) : arena.alloc<int32_t>(L);
            uint64_t* lem = out->lemma_hashes ? (out->lemma_hashes + s) : arena.alloc<uint64_t>(L);
            scilg::run_attribute_ruler(engine->model, L, in->lowers + s, is_space + s,
                                       tags, pos, morph, lem, arena);
            auto t2 = std::chrono::steady_clock::now();
            local_trans_us += std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();

            if (run_parser) {
                float* pcache = arena.alloc<float>(size_t(L + 1) * 3072);
                auto t3 = std::chrono::steady_clock::now();
                scilg::run_precompute_affine(engine->model.parser_t2v_f32, engine->model.parser_t2v_i8,
                                             engine->model.parser_pre_f32, engine->model.parser_pre_i8,
                                             engine->model.parser_pre_pad, i8_head, L, 8, tokvecs, pcache, arena);
                auto t4 = std::chrono::steady_clock::now();
                local_dense_us += std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3).count();

                int32_t* heads = out->heads ? (out->heads + s) : arena.alloc<int32_t>(L);
                int32_t* deps = out->dep_ids ? (out->dep_ids + s) : arena.alloc<int32_t>(L);
                doc_sents = out->sent_starts ? (out->sent_starts + s) : arena.alloc<int8_t>(L);
                scilg::run_parser_decode(engine->model, L, pcache, is_space + s, heads, deps, doc_sents, arena);
                auto t5 = std::chrono::steady_clock::now();
                local_trans_us += std::chrono::duration_cast<std::chrono::microseconds>(t5 - t4).count();
            }
        }

        if (run_ner) {
            auto t0 = std::chrono::steady_clock::now();
            float* ntv = use_cuda ? ner_input.data() + size_t(s) * 96 : arena.alloc<float>(size_t(L) * 96);
            if (!use_cuda) {
                scilg::run_tok2vec_doc(engine->model, engine->model.t2v_ner, i8_t2v, L,
                                       in->feats + size_t(s) * 6, row_ids + s, ntv, arena);
            }
            float* ncache = arena.alloc<float>(size_t(L + 1) * 1152);
            scilg::run_precompute_affine(engine->model.ner_t2v_f32, engine->model.ner_t2v_i8,
                                         engine->model.ner_pre_f32, engine->model.ner_pre_i8,
                                         engine->model.ner_pre_pad, i8_head, L, 3, ntv, ncache, arena);
            auto t1 = std::chrono::steady_clock::now();
            local_dense_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

            uint8_t* iob = out->ent_iob ? (out->ent_iob + s) : arena.alloc<uint8_t>(L);
            scilg::run_ner_decode(engine->model, L, ncache, doc_sents, is_space + s, iob, arena);
            auto t2 = std::chrono::steady_clock::now();
            local_trans_us += std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
        }

        dense_us.fetch_add(local_dense_us, std::memory_order_relaxed);
        trans_us.fetch_add(local_trans_us, std::memory_order_relaxed);
    });

    const double t_end = scilg::now_ms();
    if (timings) {
        double nt = static_cast<double>(engine->pool->size());
        timings->total_ms      = t_end - t_start;
        timings->dense_ms      = gpu_times.dense_ms + (dense_us.load() / 1000.0) / nt;
        timings->transition_ms = (trans_us.load() / 1000.0) / nt;
        timings->h2d_d2h_ms    = gpu_times.h2d_d2h_ms;
    }
    return 0;
}

SCI_LG_API int32_t sci_lg_lemmatize_token(
    SciLgEngine* engine,
    const char*  text,
    int32_t      pos_id,
    int32_t      morph_id,
    uint64_t     ar_lemma_hash,
    char*        out_buf,
    int32_t      out_cap
) {
    if (!engine) return -1;
    std::string lem = ar_lemma_hash ? sci_lg_get_label(engine, 4, ar_lemma_hash)
                                    : scilg::lemmatize_en_token(engine->model, text, pos_id, morph_id, 0);
    int32_t n = static_cast<int32_t>(lem.size());
    if (out_buf && out_cap > 0) {
        int32_t copy_n = (n < out_cap - 1) ? n : (out_cap - 1);
        std::memcpy(out_buf, lem.data(), copy_n);
        out_buf[copy_n] = '\0';
    }
    return n;
}

} // extern "C"
