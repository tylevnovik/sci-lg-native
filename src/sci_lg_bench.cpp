#include "sci_lg_api.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Corpus {
    int32_t n_docs = 0;
    int32_t total = 0;
    int32_t has_refs = 0;
    std::vector<uint32_t> offsets;
    std::vector<uint64_t> feats;
    std::vector<uint64_t> orths;
    std::vector<uint64_t> lowers;
    std::vector<int32_t>  row_ids;
    std::vector<uint8_t>  flags;

    bool load(const char* path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8];
        f.read(magic, 8);
        if (std::memcmp(magic, "SCILGC01", 8) != 0) return false;
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        n_docs = static_cast<int32_t>(hdr[0]);
        total  = static_cast<int32_t>(hdr[1]);
        has_refs = static_cast<int32_t>(hdr[2]);
        offsets.resize(size_t(n_docs) + 1);
        feats.resize(size_t(total) * 6);
        orths.resize(total);
        lowers.resize(total);
        row_ids.resize(total);
        flags.resize(total);
        f.read(reinterpret_cast<char*>(offsets.data()), offsets.size() * 4);
        f.read(reinterpret_cast<char*>(feats.data()), feats.size() * 8);
        f.read(reinterpret_cast<char*>(orths.data()), orths.size() * 8);
        f.read(reinterpret_cast<char*>(lowers.data()), lowers.size() * 8);
        f.read(reinterpret_cast<char*>(row_ids.data()), row_ids.size() * 4);
        f.read(reinterpret_cast<char*>(flags.data()), flags.size());
        return static_cast<bool>(f);
    }
};

static double run_timed(SciLgEngine* eng, const Corpus& c, int32_t backend, int32_t pipe,
                        int32_t batch_size, int32_t reps, SciLgTimings& agg) {
    std::vector<int32_t> tags(c.total), pos(c.total), morph(c.total), heads(c.total), deps(c.total);
    std::vector<int8_t> sents(c.total);
    std::vector<uint8_t> iob(c.total);
    std::vector<uint64_t> lems(c.total);

    auto do_once = [&](SciLgTimings& tsum) {
        tsum = {};
        for (int32_t d0 = 0; d0 < c.n_docs; d0 += batch_size) {
            int32_t d1 = std::min(c.n_docs, d0 + batch_size);
            uint32_t s = c.offsets[d0];
            uint32_t e = c.offsets[d1];
            int32_t L = static_cast<int32_t>(e - s);
            std::vector<uint32_t> sub_off(size_t(d1 - d0) + 1);
            for (int32_t k = d0; k <= d1; ++k) sub_off[k - d0] = c.offsets[k] - s;

            SciLgBatchInput in{};
            in.n_docs       = d1 - d0;
            in.total_tokens = L;
            in.doc_offsets  = sub_off.data();
            in.feats        = c.feats.data() + size_t(s) * 6;
            in.orths        = c.orths.data() + s;
            in.lowers       = c.lowers.data() + s;
            in.row_ids      = c.row_ids.data() + s;
            in.is_space     = c.flags.data() + s;

            SciLgBatchOutput out{};
            out.tag_ids      = tags.data() + s;
            out.pos_ids      = pos.data() + s;
            out.morph_ids    = morph.data() + s;
            out.heads        = heads.data() + s;
            out.dep_ids      = deps.data() + s;
            out.sent_starts  = sents.data() + s;
            out.ent_iob      = iob.data() + s;
            out.lemma_hashes = lems.data() + s;

            SciLgTimings tm{};
            int rc = sci_lg_run_batch(eng, backend, pipe, &in, &out, &tm);
            if (rc != 0) {
                std::fprintf(stderr, "Error rc=%d: %s\n", rc, sci_lg_last_error(eng));
                std::exit(2);
            }
            tsum.total_ms      += tm.total_ms;
            tsum.dense_ms      += tm.dense_ms;
            tsum.transition_ms += tm.transition_ms;
            tsum.h2d_d2h_ms    += tm.h2d_d2h_ms;
        }
    };

    SciLgTimings warm{};
    do_once(warm);
    std::vector<double> totals;
    agg = {};
    for (int32_t r = 0; r < reps; ++r) {
        SciLgTimings ts{};
        do_once(ts);
        totals.push_back(ts.total_ms);
        agg.dense_ms      += ts.dense_ms;
        agg.transition_ms += ts.transition_ms;
        agg.h2d_d2h_ms    += ts.h2d_d2h_ms;
    }
    std::sort(totals.begin(), totals.end());
    agg.dense_ms /= reps;
    agg.transition_ms /= reps;
    agg.h2d_d2h_ms /= reps;
    agg.total_ms = totals[totals.size() / 2];
    return agg.total_ms;
}

int main(int argc, char** argv) {
    const char* model_path = "data/sci_lg_native.bin";
    const char* vec_path   = "";
    const char* idx_path   = "data/sci_lg_key2row.idx";
    const char* corpus_path = "data/bench_corpus.bin";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--model") model_path = argv[i + 1];
        else if (k == "--vectors") vec_path = argv[i + 1];
        else if (k == "--idx") idx_path = argv[i + 1];
        else if (k == "--corpus") corpus_path = argv[i + 1];
    }

    Corpus c;
    if (!c.load(corpus_path)) {
        std::fprintf(stderr, "Failed to load corpus: %s\n", corpus_path);
        return 1;
    }
    std::printf("Loaded corpus: %d docs, %d tokens\n", c.n_docs, c.total);

    auto test_threads = [&](int32_t n_threads, bool try_gpu) {
        SciLgEngine* eng = sci_lg_create(model_path, vec_path, idx_path, n_threads, try_gpu ? 1 : 0);
        if (!eng) {
            std::fprintf(stderr, "Failed to create engine\n");
            std::exit(1);
        }
        const char* bnames[] = {"CPU_FP32", "CPU_INT8_ALL", "CPU_INT8_MIXED", "GPU_FP32", "GPU_FP16", "CUDA_FP32"};
        const char* pnames[] = {"FULL", "NER_ONLY", "TAG_ONLY"};
        const int32_t pipes[] = {SCI_LG_PIPE_FULL, SCI_LG_PIPE_NER_ONLY, SCI_LG_PIPE_TAG_ONLY};
        std::vector<int32_t> gpu_backends;
        if (sci_lg_has_gpu(eng)) gpu_backends = {SCI_LG_BACKEND_GPU_FP32, SCI_LG_BACKEND_GPU_FP16};
        if (sci_lg_has_cuda(eng)) gpu_backends.push_back(SCI_LG_BACKEND_CUDA_FP32);

        for (int32_t pi = 0; pi < 3; ++pi) {
            for (int32_t be : {0, 1, 2}) {
                SciLgTimings agg{};
                double ms = run_timed(eng, c, be, pipes[pi], c.n_docs, 5, agg);
                double tps = c.total / (ms / 1000.0);
                std::printf("  [%dT] %-14s %-8s bs=%4d : %7.2f ms | %10.0f tok/s (dense=%.1f, trans=%.1f)\n",
                            n_threads, bnames[be], pnames[pi], c.n_docs, ms, tps, agg.dense_ms, agg.transition_ms);
            }
            if (try_gpu) {
                for (int32_t be : gpu_backends) {
                    for (int32_t bs : {128, 512, 2048}) {
                        SciLgTimings agg{};
                        double ms = run_timed(eng, c, be, pipes[pi], bs, 5, agg);
                        double tps = c.total / (ms / 1000.0);
                        std::printf("  [GPU+%dT] %-10s %-8s bs=%4d : %7.2f ms | %10.0f tok/s (dense=%.1f, xfer=%.1f, trans=%.1f)\n",
                                    n_threads, bnames[be], pnames[pi], bs, ms, tps, agg.dense_ms, agg.h2d_d2h_ms, agg.transition_ms);
                    }
                }
            }
        }
        if (try_gpu && gpu_backends.empty()) {
            std::printf("  [GPU unavailable] %s\n", sci_lg_last_error(eng));
        }
        sci_lg_destroy(eng);
    };

    test_threads(1, false);
    test_threads(4, false);
    test_threads(8, true);
    test_threads(16, false);
    return 0;
}
