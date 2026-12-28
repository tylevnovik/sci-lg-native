#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "sci_lg_api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string get_exe_dir() {
    wchar_t buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring ws(buf);
    size_t sl = ws.find_last_of(L"\\/");
    if (sl != std::wstring::npos) ws.resize(sl);
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string out(n > 0 ? n - 1 : 0, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), -1, out.data(), n, nullptr, nullptr);
    return out;
}

static std::string find_default_file(const char* rel_data, const char* rel_root) {
    auto exists = [](const std::string& p) {
        DWORD attr = GetFileAttributesA(p.c_str());
        return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
    };
    if (exists(rel_data)) return rel_data;
    if (exists(rel_root)) return rel_root;
    std::string d = get_exe_dir();
    std::string p1 = d + "\\" + rel_data;
    if (exists(p1)) return p1;
    std::string p2 = d + "\\..\\" + rel_data;
    if (exists(p2)) return p2;
    std::string p3 = d + "\\" + rel_root;
    if (exists(p3)) return p3;
    return rel_data;
}

static std::vector<std::string> load_lines_file(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream f(path, std::ios::binary);
    if (!f) return lines;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(std::move(line));
    }
    return lines;
}

static std::vector<std::string> load_json_string_array(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream f(path, std::ios::binary);
    if (!f) return out;
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    size_t i = 0, n = s.size();
    while (i < n && s[i] != '[') ++i;
    if (i >= n) return out;
    ++i;
    auto hex4 = [&](uint32_t& cp) -> bool {
        if (i + 4 > n) return false;
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= (c - '0');
            else if (c >= 'a' && c <= 'f') cp |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= (c - 'A' + 10);
            else return false;
        }
        return true;
    };
    auto append_u8 = [](std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) dst.push_back(char(cp));
        else if (cp <= 0x7FFu) { dst.push_back(char(0xC0 | (cp >> 6))); dst.push_back(char(0x80 | (cp & 0x3F))); }
        else if (cp <= 0xFFFFu) {
            dst.push_back(char(0xE0 | (cp >> 12)));
            dst.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            dst.push_back(char(0xF0 | (cp >> 18)));
            dst.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            dst.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(char(0x80 | (cp & 0x3F)));
        }
    };
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) ++i;
        if (i >= n || s[i] == ']') break;
        if (s[i] != '"') break;
        ++i;
        std::string item;
        while (i < n && s[i] != '"') {
            char c = s[i++];
            if (c == '\\' && i < n) {
                char e = s[i++];
                switch (e) {
                    case '"': item.push_back('"'); break;
                    case '\\': item.push_back('\\'); break;
                    case '/': item.push_back('/'); break;
                    case 'b': item.push_back('\b'); break;
                    case 'f': item.push_back('\f'); break;
                    case 'n': item.push_back('\n'); break;
                    case 'r': item.push_back('\r'); break;
                    case 't': item.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (hex4(cp)) {
                            if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                                i += 2; uint32_t lo = 0;
                                if (hex4(lo)) cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            append_u8(item, cp);
                        }
                        break;
                    }
                    default: item.push_back(e); break;
                }
            } else {
                item.push_back(c);
            }
        }
        if (i < n && s[i] == '"') ++i;
        out.push_back(std::move(item));
    }
    return out;
}

static void print_usage() {
    std::fprintf(stderr,
        "sci_lg.exe — Zero-Python native en_core_sci_lg 0.5.4 CLI\n"
        "Usage:\n"
        "  sci_lg.exe [options] (--text \"...\" | --file <path> | --stdin | --bench-texts <json/txt>)\n\n"
        "Options:\n"
        "  --model <path>        Path to sci_lg_native.bin (auto-detected)\n"
        "  --idx <path>          Path to sci_lg_key2row.idx (auto-detected)\n"
        "  --vectors <path>      Optional override for vocab/vectors\n"
        "  --tokenizer <mode>    pcre2 (Route A, default) | fast (Route B, zero-regex FSM)\n"
        "  --no-cache            Disable per-thread tokenizer span cache\n"
        "  --backend <mode>      cpu_fp32 (default) | cpu_int8 | cpu_int8_mixed | gpu_fp32 | gpu_fp16\n"
        "  --pipe <mode>         full (default) | ner_only | syntax\n"
        "  --threads <N>         Worker threads (default: 8)\n"
        "  --format <fmt>        table (default) | json | jsonl | ents\n"
        "  --text \"...\"          Input English text (repeatable)\n"
        "  --file <path>         Read one document per line from UTF-8 text file\n"
        "  --stdin               Read documents line by line from stdin\n"
        "  --bench-texts <path>  Benchmark A vs B tokenizers + raw-text E2E on JSON/txt corpus\n"
        "  --reps <N>            Benchmark repetitions (default: 5)\n"
    );
}

struct EntitySpan {
    std::string text;
    uint32_t start;
    uint32_t end;
    uint32_t start_char;
    uint32_t end_char;
};

static std::vector<EntitySpan> collect_entities(
    const std::string& doc_text,
    const SciLgTextResult& res,
    uint32_t s,
    uint32_t e
) {
    std::vector<EntitySpan> ents;
    int32_t cur = -1;
    auto flush = [&](int32_t end_tok) {
        uint32_t bs = res.byte_starts[s + cur];
        uint32_t be = res.byte_ends[s + end_tok - 1];
        ents.push_back({doc_text.substr(bs, be - bs), uint32_t(cur), uint32_t(end_tok), bs, be});
    };
    for (uint32_t i = s; i < e; ++i) {
        int32_t j = static_cast<int32_t>(i - s);
        uint8_t code = res.ent_iob[i];
        if (code == 3) {
            if (cur >= 0) flush(j);
            cur = j;
        } else if (code == 1) {
            if (cur < 0) cur = j;
        } else {
            if (cur >= 0) { flush(j); cur = -1; }
        }
    }
    if (cur >= 0) flush(static_cast<int32_t>(e - s));
    return ents;
}

static std::string get_lemma(SciLgEngine* eng, const std::string& tok_text,
                             int32_t pos_id, int32_t morph_id, uint64_t ar_hash) {
    if (ar_hash != 0) {
        const char* s = sci_lg_get_label(eng, 4, ar_hash);
        if (s && *s) return s;
    }
    char buf[256];
    int32_t n = sci_lg_lemmatize_token(eng, tok_text.c_str(), pos_id, morph_id, ar_hash, buf, sizeof(buf));
    if (n < 0) return tok_text;
    if (n < static_cast<int32_t>(sizeof(buf))) return std::string(buf, n);
    std::string big(n + 1, '\0');
    sci_lg_lemmatize_token(eng, tok_text.c_str(), pos_id, morph_id, ar_hash, big.data(), n + 1);
    big.resize(n);
    return big;
}

} // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);

    std::string model_path = find_default_file("data\\sci_lg_native.bin", "sci_lg_native.bin");
    std::string idx_path   = find_default_file("data\\sci_lg_key2row.idx", "sci_lg_key2row.idx");
    std::string vec_path;
    std::string tok_name   = "pcre2";
    std::string back_name  = "cpu_fp32";
    std::string pipe_name  = "full";
    std::string fmt        = "table";
    std::string file_path;
    std::string bench_path;
    int32_t threads = 8;
    int32_t reps = 5;
    bool use_cache = true;
    bool use_stdin = false;
    std::vector<std::string> texts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(1); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--model")       model_path = need_val("--model");
        else if (a == "--idx")         idx_path   = need_val("--idx");
        else if (a == "--vectors")     vec_path   = need_val("--vectors");
        else if (a == "--tokenizer")   tok_name   = need_val("--tokenizer");
        else if (a == "--no-cache")    use_cache  = false;
        else if (a == "--backend")     back_name  = need_val("--backend");
        else if (a == "--pipe")        pipe_name  = need_val("--pipe");
        else if (a == "--threads")     threads    = std::atoi(need_val("--threads"));
        else if (a == "--format")      fmt        = need_val("--format");
        else if (a == "--text")        texts.emplace_back(need_val("--text"));
        else if (a == "--file")        file_path  = need_val("--file");
        else if (a == "--stdin")       use_stdin  = true;
        else if (a == "--bench-texts") bench_path = need_val("--bench-texts");
        else if (a == "--reps")        reps       = std::max(1, std::atoi(need_val("--reps")));
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 1; }
    }

    int32_t tok_mode = (tok_name == "fast") ? SCI_LG_TOK_FAST :
                       (tok_name == "pcre2") ? SCI_LG_TOK_PCRE2 : -1;
    if (tok_mode < 0) { std::fprintf(stderr, "Invalid --tokenizer: %s\n", tok_name.c_str()); return 1; }

    int32_t backend = SCI_LG_BACKEND_CPU_FP32;
    if (back_name == "cpu_fp32") backend = SCI_LG_BACKEND_CPU_FP32;
    else if (back_name == "cpu_int8" || back_name == "cpu_int8_all") backend = SCI_LG_BACKEND_CPU_INT8_ALL;
    else if (back_name == "cpu_int8_mixed") backend = SCI_LG_BACKEND_CPU_INT8_MIXED;
    else if (back_name == "gpu_fp32") backend = SCI_LG_BACKEND_GPU_FP32;
    else if (back_name == "gpu_fp16") backend = SCI_LG_BACKEND_GPU_FP16;
    else { std::fprintf(stderr, "Invalid --backend: %s\n", back_name.c_str()); return 1; }

    int32_t pipeline = SCI_LG_PIPE_FULL;
    if (pipe_name == "full") pipeline = SCI_LG_PIPE_FULL;
    else if (pipe_name == "ner_only") pipeline = SCI_LG_PIPE_NER_ONLY;
    else if (pipe_name == "syntax") pipeline = SCI_LG_PIPE_SYNTAX;
    else { std::fprintf(stderr, "Invalid --pipe: %s\n", pipe_name.c_str()); return 1; }

    bool need_gpu = (backend == SCI_LG_BACKEND_GPU_FP32 || backend == SCI_LG_BACKEND_GPU_FP16 || !bench_path.empty());

    SciLgEngine* eng = sci_lg_create(model_path.c_str(), vec_path.c_str(), idx_path.c_str(), threads, need_gpu ? 1 : 0);
    if (!eng) {
        std::fprintf(stderr, "Failed to initialize engine (model=%s, idx=%s)\n", model_path.c_str(), idx_path.c_str());
        return 1;
    }
    if (!sci_lg_has_tokenizer(eng)) {
        std::fprintf(stderr, "Model binary has no embedded tokenizer metadata. Re-run tools/export_model.py\n");
        sci_lg_destroy(eng);
        return 1;
    }

    // Built-in A vs B raw-text benchmark mode
    if (!bench_path.empty()) {
        std::vector<std::string> btexts = (bench_path.size() >= 5 && bench_path.substr(bench_path.size() - 5) == ".json")
            ? load_json_string_array(bench_path)
            : load_lines_file(bench_path);
        if (btexts.empty()) {
            std::fprintf(stderr, "No benchmark texts loaded from %s\n", bench_path.c_str());
            sci_lg_destroy(eng);
            return 1;
        }
        std::vector<const char*> ptrs(btexts.size());
        std::vector<uint32_t> lens(btexts.size());
        for (size_t i = 0; i < btexts.size(); ++i) {
            ptrs[i] = btexts[i].c_str();
            lens[i] = static_cast<uint32_t>(btexts[i].size());
        }
        std::printf("Loaded %zu docs from %s | threads=%d | GPU=%s\n",
                    btexts.size(), bench_path.c_str(), threads, sci_lg_has_gpu(eng) ? "YES" : "NO");

        auto bench_tok = [&](int32_t tm, const char* tname, int32_t cache_on, const char* cname) {
            // Warmup if cached
            if (cache_on) {
                int32_t tot = 0;
                sci_lg_tokenize_batch(eng, tm, 1, int32_t(btexts.size()), ptrs.data(), lens.data(), nullptr, nullptr, 0, &tot);
            }
            std::vector<double> ms_list;
            int32_t total_toks = 0;
            for (int32_t r = 0; r < reps; ++r) {
                auto a = std::chrono::steady_clock::now();
                sci_lg_tokenize_batch(eng, tm, cache_on, int32_t(btexts.size()), ptrs.data(), lens.data(), nullptr, nullptr, 0, &total_toks);
                auto b = std::chrono::steady_clock::now();
                ms_list.push_back(std::chrono::duration<double, std::milli>(b - a).count());
            }
            std::sort(ms_list.begin(), ms_list.end());
            double med = ms_list[ms_list.size() / 2];
            std::printf("  [TOK %dT] %-6s %-4s : %7.2f ms | %10.0f tok/s (%d toks)\n",
                        threads, tname, cname, med, total_toks / (med / 1000.0), total_toks);
        };
        std::printf("=== Pure Native Tokenization ===\n");
        bench_tok(SCI_LG_TOK_PCRE2, "pcre2", 0, "cold");
        bench_tok(SCI_LG_TOK_PCRE2, "pcre2", 1, "warm");
        bench_tok(SCI_LG_TOK_FAST,  "fast",  0, "cold");
        bench_tok(SCI_LG_TOK_FAST,  "fast",  1, "warm");

        std::printf("=== Zero-Python Raw-Text E2E (Tokenize + Infer) ===\n");
        auto bench_e2e = [&](int32_t tm, const char* tname, int32_t be, const char* bname, int32_t pi, const char* pname) {
            SciLgTextResult warm{};
            if (sci_lg_run_texts(eng, tm, 1, be, pi, int32_t(btexts.size()), ptrs.data(), lens.data(), &warm) != 0) {
                std::fprintf(stderr, "E2E error (%s/%s): %s\n", tname, bname, sci_lg_last_error(eng));
                return;
            }
            sci_lg_free_text_result(&warm);
            std::vector<double> totals, toks, infs;
            int32_t n_toks = 0;
            for (int32_t r = 0; r < reps; ++r) {
                SciLgTextResult res{};
                sci_lg_run_texts(eng, tm, 1, be, pi, int32_t(btexts.size()), ptrs.data(), lens.data(), &res);
                totals.push_back(res.tok_ms + res.infer_ms);
                toks.push_back(res.tok_ms);
                infs.push_back(res.infer_ms);
                n_toks = res.total_tokens;
                sci_lg_free_text_result(&res);
            }
            std::sort(totals.begin(), totals.end());
            std::sort(toks.begin(), toks.end());
            std::sort(infs.begin(), infs.end());
            double med = totals[totals.size() / 2];
            std::printf("  [E2E %dT] %-5s %-12s %-8s : %7.2f ms | %10.0f tok/s (tok=%.2f, infer=%.2f)\n",
                        threads, tname, bname, pname, med, n_toks / (med / 1000.0),
                        toks[toks.size() / 2], infs[infs.size() / 2]);
        };
        for (auto [tm, tn] : {std::pair{SCI_LG_TOK_PCRE2, "pcre2"}, std::pair{SCI_LG_TOK_FAST, "fast"}}) {
            for (auto [pi, pn] : {std::pair{SCI_LG_PIPE_FULL, "FULL"}, std::pair{SCI_LG_PIPE_NER_ONLY, "NER_ONLY"}}) {
                bench_e2e(tm, tn, SCI_LG_BACKEND_CPU_FP32, "CPU_FP32", pi, pn);
                bench_e2e(tm, tn, SCI_LG_BACKEND_CPU_INT8_ALL, "CPU_INT8_ALL", pi, pn);
                if (sci_lg_has_gpu(eng)) {
                    bench_e2e(tm, tn, SCI_LG_BACKEND_GPU_FP32, "GPU_FP32", pi, pn);
                }
            }
        }
        sci_lg_destroy(eng);
        return 0;
    }

    if (!file_path.empty()) {
        auto fl = load_lines_file(file_path);
        texts.insert(texts.end(), fl.begin(), fl.end());
    }
    if (use_stdin) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) texts.push_back(std::move(line));
        }
    }
    if (texts.empty()) {
        print_usage();
        sci_lg_destroy(eng);
        return 1;
    }

    std::vector<const char*> ptrs(texts.size());
    std::vector<uint32_t> lens(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        ptrs[i] = texts[i].c_str();
        lens[i] = static_cast<uint32_t>(texts[i].size());
    }

    SciLgTextResult res{};
    int32_t rc = sci_lg_run_texts(eng, tok_mode, use_cache ? 1 : 0, backend, pipeline,
                                  int32_t(texts.size()), ptrs.data(), lens.data(), &res);
    if (rc != 0) {
        std::fprintf(stderr, "Execution failed (rc=%d): %s\n", rc, sci_lg_last_error(eng));
        sci_lg_destroy(eng);
        return 2;
    }

    const bool has_syntax = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_SYNTAX);
    const bool has_ner    = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_NER_ONLY);
    const char* iob_str[] = {"", "I", "O", "B"};

    if (fmt == "json" || fmt == "jsonl") {
        if (fmt == "json") std::cout << "[\n";
        for (size_t d = 0; d < texts.size(); ++d) {
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            auto ents = has_ner ? collect_entities(texts[d], res, s, e) : std::vector<EntitySpan>{};
            std::cout << (fmt == "json" ? "  {" : "{");
            std::cout << "\"text\":\"" << json_escape(texts[d]) << "\"";
            if (has_syntax) {
                std::cout << ",\"tokens\":[";
                for (uint32_t i = s; i < e; ++i) {
                    if (i > s) std::cout << ",";
                    std::string tt = texts[d].substr(res.byte_starts[i], res.byte_ends[i] - res.byte_starts[i]);
                    std::string lem = get_lemma(eng, tt, res.pos_ids[i], res.morph_ids[i], res.lemma_hashes[i]);
                    std::cout << "{\"text\":\"" << json_escape(tt) << "\""
                              << ",\"lemma\":\"" << json_escape(lem) << "\""
                              << ",\"pos\":\"" << sci_lg_get_label(eng, 1, res.pos_ids[i]) << "\""
                              << ",\"tag\":\"" << json_escape(sci_lg_get_label(eng, 0, res.tag_ids[i])) << "\""
                              << ",\"morph\":\"" << sci_lg_get_label(eng, 2, res.morph_ids[i]) << "\""
                              << ",\"dep\":\"" << sci_lg_get_label(eng, 3, res.dep_ids[i]) << "\""
                              << ",\"head\":" << (int32_t(i - s) + res.heads[i]);
                    if (has_ner) std::cout << ",\"ent_iob\":\"" << iob_str[res.ent_iob[i] & 3] << "\"";
                    std::cout << "}";
                }
                std::cout << "]";
            }
            if (has_ner) {
                std::cout << ",\"entities\":[";
                for (size_t k = 0; k < ents.size(); ++k) {
                    if (k > 0) std::cout << ",";
                    std::cout << "{\"text\":\"" << json_escape(ents[k].text) << "\""
                              << ",\"label\":\"ENTITY\""
                              << ",\"start\":" << ents[k].start
                              << ",\"end\":" << ents[k].end
                              << ",\"start_char\":" << ents[k].start_char
                              << ",\"end_char\":" << ents[k].end_char << "}";
                }
                std::cout << "]";
            }
            std::cout << "}" << (fmt == "json" && d + 1 < texts.size() ? ",\n" : "\n");
        }
        if (fmt == "json") std::cout << "]\n";
    } else if (fmt == "ents") {
        for (size_t d = 0; d < texts.size(); ++d) {
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            auto ents = collect_entities(texts[d], res, s, e);
            for (size_t k = 0; k < ents.size(); ++k) {
                if (k > 0) std::cout << "\t";
                std::cout << ents[k].text;
            }
            std::cout << "\n";
        }
    } else {
        for (size_t d = 0; d < texts.size(); ++d) {
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            std::printf("=== Doc %zu (tok=%s, backend=%s, pipe=%s | tok=%.2fms, infer=%.2fms) ===\n",
                        d, tok_name.c_str(), back_name.c_str(), pipe_name.c_str(), res.tok_ms, res.infer_ms);
            std::printf("Text: %s\n", texts[d].c_str());
            if (has_ner) {
                auto ents = collect_entities(texts[d], res, s, e);
                std::printf("Entities:");
                for (const auto& en : ents) {
                    std::printf(" [\"%s\" (%u:%u)]", en.text.c_str(), en.start_char, en.end_char);
                }
                std::printf("\n");
            }
            if (has_syntax) {
                std::printf("%-18s %-18s %-7s %-6s %-12s %-5s %s\n",
                            "TOKEN", "LEMMA", "POS", "TAG", "DEP", "HEAD", "IOB");
                for (uint32_t i = s; i < e; ++i) {
                    std::string tt = texts[d].substr(res.byte_starts[i], res.byte_ends[i] - res.byte_starts[i]);
                    std::string lem = get_lemma(eng, tt, res.pos_ids[i], res.morph_ids[i], res.lemma_hashes[i]);
                    std::printf("%-18s %-18s %-7s %-6s %-12s %-5d %s\n",
                                tt.c_str(), lem.c_str(),
                                sci_lg_get_label(eng, 1, res.pos_ids[i]),
                                sci_lg_get_label(eng, 0, res.tag_ids[i]),
                                sci_lg_get_label(eng, 3, res.dep_ids[i]),
                                int32_t(i - s) + res.heads[i],
                                has_ner ? iob_str[res.ent_iob[i] & 3] : "");
                }
            }
        }
    }

    sci_lg_free_text_result(&res);
    sci_lg_destroy(eng);
    return 0;
}
