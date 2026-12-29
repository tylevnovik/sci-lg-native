#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <shellapi.h>

#include "sci_lg_api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// UTF-8 / Windows helpers
// ============================================================================
static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

static std::string wide_to_utf8(const wchar_t* ws, int len = -1) {
    if (!ws || (len == 0)) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, ws, len, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, len, out.data(), n, nullptr, nullptr);
    if (len == -1 && !out.empty() && out.back() == '\0') out.pop_back();
    return out;
}

static std::vector<std::string> get_utf8_args() {
    int argc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (!wargv) return args;
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        args.push_back(wide_to_utf8(wargv[i]));
    }
    LocalFree(wargv);
    return args;
}

static std::string get_exe_dir() {
    wchar_t buf[MAX_PATH]{};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring ws(buf, n);
    size_t sl = ws.find_last_of(L"\\/");
    if (sl != std::wstring::npos) ws.resize(sl);
    return wide_to_utf8(ws.c_str(), static_cast<int>(ws.size()));
}

static std::string get_env_utf8(const wchar_t* name) {
    wchar_t buf[32768];
    DWORD n = GetEnvironmentVariableW(name, buf, 32768);
    if (n == 0 || n >= 32768) return {};
    return wide_to_utf8(buf, static_cast<int>(n));
}

static bool file_exists_utf8(const std::string& p) {
    if (p.empty()) return false;
    std::wstring wp = utf8_to_wide(p);
    DWORD attr = GetFileAttributesW(wp.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static FILE* open_utf8(const std::string& path, const wchar_t* mode) {
    std::wstring wp = utf8_to_wide(path);
    return _wfopen(wp.c_str(), mode);
}

static std::string find_model_file(const wchar_t* env_name, const char* filename) {
    std::string ev = get_env_utf8(env_name);
    if (!ev.empty() && file_exists_utf8(ev)) return ev;
    std::string d = get_exe_dir();
    std::string f(filename);
    std::string cands[] = {
        d + "\\model\\" + f,
        d + "\\" + f,
        d + "\\data\\" + f,
        d + "\\..\\data\\" + f,
        "model\\" + f,
        "data\\" + f,
        f
    };
    for (const auto& c : cands) {
        if (file_exists_utf8(c)) return c;
    }
    return {};
}

static std::string find_vectors_file() {
    std::string ev = get_env_utf8(L"SCI_LG_VECTORS");
    if (!ev.empty() && file_exists_utf8(ev)) return ev;
    std::string d = get_exe_dir();
    std::string dirs[] = {
        d + "\\model",
        d,
        d + "\\data",
        d + "\\..\\data",
        "model",
        "data",
        "."
    };
    const char* names[] = {"sci_lg_vectors_proj_i8.bin", "sci_lg_vectors.bin"};
    for (const auto& dir : dirs) {
        for (const char* nm : names) {
            std::string c = dir + "\\" + nm;
            if (file_exists_utf8(c)) return c;
        }
    }
    return {};
}

static std::string detect_vectors_label(const std::string& vpath) {
    if (vpath.empty()) return "<resolved next to model>";
    FILE* fp = open_utf8(vpath, L"rb");
    if (!fp) return vpath;
    char magic[8]{};
    size_t n = std::fread(magic, 1, 8, fp);
    std::fclose(fp);
    if (n == 8 && std::memcmp(magic, "SCIVPI8\0", 8) == 0) {
        return vpath + " [pre-projected INT8, 120 MB]";
    }
    return vpath + " [raw FP32, 480 MB]";
}

static std::string find_bench_file() {
    std::string d = get_exe_dir();
    std::string cands[] = {
        d + "\\bench\\bench_texts.json",
        d + "\\data\\bench_texts.json",
        d + "\\..\\data\\bench_texts.json",
        "bench\\bench_texts.json",
        "data\\bench_texts.json",
        "bench_texts.json"
    };
    for (const auto& c : cands) {
        if (file_exists_utf8(c)) return c;
    }
    return {};
}

static void strip_bom(std::string& s) {
    if (s.size() >= 3 &&
        static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB &&
        static_cast<unsigned char>(s[2]) == 0xBF) {
        s.erase(0, 3);
    }
}

static bool read_line_fp(FILE* fp, std::string& out) {
    out.clear();
    char buf[8192];
    bool got_any = false;
    while (std::fgets(buf, sizeof(buf), fp)) {
        got_any = true;
        size_t len = std::strlen(buf);
        if (len > 0 && buf[len - 1] == '\n') {
            out.append(buf, len - 1);
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }
        out.append(buf, len);
    }
    if (got_any && !out.empty() && out.back() == '\r') out.pop_back();
    return got_any;
}

static std::string read_all_utf8(const std::string& path) {
    FILE* fp = open_utf8(path, L"rb");
    if (!fp) return {};
    std::string out;
    char buf[65536];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        out.append(buf, n);
    }
    std::fclose(fp);
    strip_bom(out);
    return out;
}

// ============================================================================
// CPU feature detection (AVX-512F & AVX-512 VNNI)
// ============================================================================
struct CpuFeatures {
    bool avx512f = false;
    bool avx512vnni = false;
    int32_t logical_threads = 8;
};

static CpuFeatures detect_cpu_features() {
    CpuFeatures f{};
    unsigned int hw = std::thread::hardware_concurrency();
    f.logical_threads = (hw > 0) ? static_cast<int32_t>(hw) : 8;
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] >= 7) {
        int info7[4]{};
        __cpuidex(info7, 7, 0);
        f.avx512f    = (info7[1] & (1 << 16)) != 0; // EBX bit 16
        f.avx512vnni = (info7[2] & (1 << 11)) != 0; // ECX bit 11
    }
    return f;
}

// ============================================================================
// Fast JSON helpers (zero external deps)
// ============================================================================
static inline void append_json_escaped(std::string& out, const char* s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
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
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
}

static inline void append_json_escaped(std::string& out, const std::string& s) {
    append_json_escaped(out, s.data(), s.size());
}

static inline void append_utf8_cp(std::string& dst, uint32_t cp) {
    if (cp <= 0x7Fu) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

static bool parse_hex4(const std::string& s, size_t& i, uint32_t& cp) {
    if (i + 4 > s.size()) return false;
    cp = 0;
    for (int k = 0; k < 4; ++k) {
        char c = s[i++];
        cp <<= 4;
        if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    return true;
}

static bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    size_t n = s.size();
    if (i >= n || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < n) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < n) {
            char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (parse_hex4(s, i, cp)) {
                        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                            size_t save = i;
                            i += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(s, i, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                i = save;
                            }
                        }
                        append_utf8_cp(out, cp);
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static void skip_json_ws(const std::string& s, size_t& i) {
    size_t n = s.size();
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static bool skip_json_value(const std::string& s, size_t& i) {
    skip_json_ws(s, i);
    size_t n = s.size();
    if (i >= n) return false;
    char c = s[i];
    if (c == '"') {
        ++i;
        while (i < n) {
            char ch = s[i++];
            if (ch == '\\' && i < n) { ++i; continue; }
            if (ch == '"') return true;
        }
        return false;
    } else if (c == '{' || c == '[') {
        char close_ch = (c == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < n && depth > 0) {
            char ch = s[i++];
            if (ch == '"') {
                while (i < n) {
                    char q = s[i++];
                    if (q == '\\' && i < n) { ++i; continue; }
                    if (q == '"') break;
                }
            } else if (ch == c) {
                ++depth;
            } else if (ch == close_ch) {
                --depth;
            }
        }
        return depth == 0;
    } else {
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
            ++i;
        }
        return true;
    }
}

// Robust top-level JSON string field extractor (skips nested objects/arrays & decodes escapes)
static bool extract_json_string_field(const std::string& line, const std::string& field, std::string& out) {
    size_t i = 0, n = line.size();
    skip_json_ws(line, i);
    if (i >= n || line[i] != '{') return false;
    ++i;
    std::string key;
    while (i < n) {
        skip_json_ws(line, i);
        if (i >= n || line[i] == '}') return false;
        if (line[i] == ',') { ++i; continue; }
        if (!parse_json_string(line, i, key)) return false;
        skip_json_ws(line, i);
        if (i >= n || line[i] != ':') return false;
        ++i;
        skip_json_ws(line, i);
        if (key == field) {
            if (i < n && line[i] == '"') {
                return parse_json_string(line, i, out);
            }
            return false;
        }
        if (!skip_json_value(line, i)) return false;
    }
    return false;
}

static std::vector<std::string> load_json_string_array(const std::string& path) {
    std::vector<std::string> out;
    std::string s = read_all_utf8(path);
    size_t i = 0, n = s.size();
    skip_json_ws(s, i);
    if (i >= n || s[i] != '[') return out;
    ++i;
    while (i < n) {
        skip_json_ws(s, i);
        if (i >= n || s[i] == ']') break;
        if (s[i] == ',') { ++i; continue; }
        std::string item;
        if (!parse_json_string(s, i, item)) break;
        out.push_back(std::move(item));
    }
    return out;
}

static std::vector<std::string> load_lines_file(const std::string& path, bool keep_empty = false) {
    std::vector<std::string> lines;
    FILE* fp = open_utf8(path, L"rb");
    if (!fp) return lines;
    std::string line;
    bool first = true;
    while (read_line_fp(fp, line)) {
        if (first) { strip_bom(line); first = false; }
        if (keep_empty || !line.empty()) lines.push_back(std::move(line));
    }
    std::fclose(fp);
    return lines;
}

// ============================================================================
// Usage & formatting helpers
// ============================================================================
static const char* backend_name(int32_t be) {
    switch (be) {
        case SCI_LG_BACKEND_CPU_FP32:       return "cpu_fp32";
        case SCI_LG_BACKEND_CPU_INT8_ALL:   return "cpu_int8";
        case SCI_LG_BACKEND_CPU_INT8_MIXED: return "cpu_int8_mixed";
        case SCI_LG_BACKEND_GPU_FP32:       return "gpu_fp32";
        case SCI_LG_BACKEND_GPU_FP16:       return "gpu_fp16";
        case SCI_LG_BACKEND_CUDA_FP32:      return "cuda_fp32";
        default:                            return "unknown";
    }
}

static const char* pipe_name_str(int32_t p) {
    switch (p) {
        case SCI_LG_PIPE_FULL:     return "full";
        case SCI_LG_PIPE_NER_ONLY: return "ner_only";
        case SCI_LG_PIPE_SYNTAX:   return "syntax";
        case SCI_LG_PIPE_TAG_ONLY: return "tag_only";
        default:                   return "unknown";
    }
}

static const char* tok_name_str(int32_t t) {
    return (t == SCI_LG_TOK_FAST) ? "fast" : "pcre2";
}

static void print_usage() {
    std::fprintf(stderr,
        "sci_lg.exe — Zero-Python native en_core_sci_lg 0.5.4 CLI\n"
        "Defaults: auto threads, fast FSM tokenizer, pipeline-specific backend selection.\n\n"
        "Usage:\n"
        "  sci_lg.exe [options] \"text to analyze...\"\n"
        "  sci_lg.exe [options] (--text \"...\" | -i <file> | --jsonl-in <file> | --json-in <file> | --stdin)\n"
        "  sci_lg.exe [options] --bench [--bench-texts <json/txt>] [--bench-all] [--reps <N>]\n"
        "  sci_lg.exe --info\n\n"
        "Input options:\n"
        "  \"...\"                    Positional input text (repeatable)\n"
        "  --text \"...\"             Input UTF-8 text (repeatable)\n"
        "  -i, --input, --file <p>  UTF-8 plain text file (one document per line)\n"
        "  --jsonl-in <path>        JSONL file; extracts string field specified by --text-field\n"
        "  --text-field <name>      JSON field name for --jsonl-in (default: text)\n"
        "  --json-in <path>         JSON file containing an array of strings\n"
        "  --stdin, -               Stream documents line by line from stdin\n"
        "  --keep-empty             Keep empty lines to preserve 1:1 line numbers\n"
        "  --batch-size <N>         Docs per batch chunk (default: 2048; 0 = single batch)\n\n"
        "Output options:\n"
        "  -o, --output <path>      Write UTF-8 output directly to file (avoids PowerShell redirection encoding)\n"
        "  --format <fmt>           auto (default) | table | json | jsonl | ents | tsv\n"
        "                           (auto: table for inline text, jsonl for batch/file/stdin)\n"
        "  --stats                  Always print throughput summary to stderr\n"
        "  -q, --quiet              Suppress batch throughput summary on stderr\n\n"
        "Engine & speed options:\n"
        "  --pipe <mode>            full (default) | ner_only | syntax | tag_only\n"
        "  --backend <mode>         auto (default) | cpu_int8 | cpu_int8_all | cpu_int8_mixed |\n"
        "                           cpu_fp32 | gpu_fp32 | gpu_fp16 | cuda_fp32\n"
        "                           (auto: gpu_fp32 for ROCm ner_only, cuda_fp32 for CUDA tag_only,\n"
        "                            otherwise cpu_int8)\n"
        "  --tokenizer <mode>       fast (default, Route B C++ FSM) | pcre2 (Route A PCRE2-JIT)\n"
        "  --exact                  Preset: --tokenizer pcre2 --backend cpu_fp32\n"
        "  --threads <N|auto>       Worker threads (default: auto = all logical CPUs)\n"
        "  --cache / --no-cache     Enable/disable per-thread tokenizer span cache (default: enabled)\n"
        "  --no-gpu                 Disable both ROCm and CUDA\n\n"
        "Model path overrides (auto-detected from exe\\model\\, exe\\, data\\, or env SCI_LG_*):\n"
        "  --model <path>           Path to sci_lg_native.bin (env: SCI_LG_MODEL)\n"
        "  --idx <path>             Path to sci_lg_key2row.idx (env: SCI_LG_IDX)\n"
        "  --vectors <path>         Path to sci_lg_vectors.bin (env: SCI_LG_VECTORS)\n\n"
        "Diagnostics & benchmarking:\n"
        "  --info                   Print detected model paths, CPU ISA, GPU status, and defaults\n"
        "  --bench                  Reproduce full tokenizer + E2E + pure-inference peak benchmarks\n"
        "  --bench-texts <path>     Custom JSON/txt corpus for --bench (auto-uses bundled bench_texts.json)\n"
        "  --bench-all              Include cpu_int8_mixed, gpu_fp16, syntax and tag_only in --bench\n"
        "  --reps <N>               Benchmark repetitions per row (default: 5)\n"
        "  -h, --help               Show this help message\n"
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

static void write_str(FILE* fp, const std::string& s) {
    if (!s.empty()) std::fwrite(s.data(), 1, s.size(), fp);
}

static void write_batch_output(
    FILE* out_fp,
    SciLgEngine* eng,
    const std::string& fmt,
    const std::string& tok_name,
    const std::string& back_name,
    const std::string& pipe_name,
    int32_t pipeline,
    const std::vector<std::string>& docs,
    const SciLgTextResult& res,
    uint64_t doc_base_id,
    bool& json_need_comma,
    std::string& scratch
) {
    const bool has_syntax = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_SYNTAX);
    const bool has_tags   = has_syntax || pipeline == SCI_LG_PIPE_TAG_ONLY;
    const bool has_ner    = (pipeline == SCI_LG_PIPE_FULL || pipeline == SCI_LG_PIPE_NER_ONLY);
    const char* iob_str[] = {"", "I", "O", "B"};

    scratch.clear();
    if (fmt == "json" || fmt == "jsonl") {
        const bool is_arr = (fmt == "json");
        for (size_t d = 0; d < docs.size(); ++d) {
            if (is_arr) {
                if (json_need_comma) scratch += ",\n";
                json_need_comma = true;
                scratch += "  {";
            } else {
                scratch += "{";
            }
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            scratch += "\"text\":\"";
            append_json_escaped(scratch, docs[d]);
            scratch += "\"";
            if (has_tags) {
                scratch += ",\"tokens\":[";
                for (uint32_t i = s; i < e; ++i) {
                    if (i > s) scratch += ",";
                    std::string tt = docs[d].substr(res.byte_starts[i], res.byte_ends[i] - res.byte_starts[i]);
                    std::string lem = get_lemma(eng, tt, res.pos_ids[i], res.morph_ids[i], res.lemma_hashes[i]);
                    scratch += "{\"text\":\"";
                    append_json_escaped(scratch, tt);
                    scratch += "\",\"lemma\":\"";
                    append_json_escaped(scratch, lem);
                    scratch += "\",\"pos\":\"";
                    scratch += sci_lg_get_label(eng, 1, res.pos_ids[i]);
                    scratch += "\",\"tag\":\"";
                    const char* tg = sci_lg_get_label(eng, 0, res.tag_ids[i]);
                    append_json_escaped(scratch, tg, std::strlen(tg));
                    scratch += "\",\"morph\":\"";
                    scratch += sci_lg_get_label(eng, 2, res.morph_ids[i]);
                    scratch += "\"";
                    if (has_syntax) {
                        scratch += ",\"dep\":\"";
                        scratch += sci_lg_get_label(eng, 3, res.dep_ids[i]);
                        scratch += "\",\"head\":";
                        scratch += std::to_string(int32_t(i - s) + res.heads[i]);
                    }
                    if (has_ner) {
                        scratch += ",\"ent_iob\":\"";
                        scratch += iob_str[res.ent_iob[i] & 3];
                        scratch += "\"";
                    }
                    scratch += "}";
                }
                scratch += "]";
            }
            if (has_ner) {
                auto ents = collect_entities(docs[d], res, s, e);
                scratch += ",\"entities\":[";
                for (size_t k = 0; k < ents.size(); ++k) {
                    if (k > 0) scratch += ",";
                    scratch += "{\"text\":\"";
                    append_json_escaped(scratch, ents[k].text);
                    scratch += "\",\"label\":\"ENTITY\",\"start\":";
                    scratch += std::to_string(ents[k].start);
                    scratch += ",\"end\":";
                    scratch += std::to_string(ents[k].end);
                    scratch += ",\"start_char\":";
                    scratch += std::to_string(ents[k].start_char);
                    scratch += ",\"end_char\":";
                    scratch += std::to_string(ents[k].end_char);
                    scratch += "}";
                }
                scratch += "]";
            }
            scratch += is_arr ? "}" : "}\n";
            if (scratch.size() >= (1u << 20)) {
                write_str(out_fp, scratch);
                scratch.clear();
            }
        }
        write_str(out_fp, scratch);
    } else if (fmt == "ents") {
        for (size_t d = 0; d < docs.size(); ++d) {
            if (has_ner) {
                uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
                auto ents = collect_entities(docs[d], res, s, e);
                for (size_t k = 0; k < ents.size(); ++k) {
                    if (k > 0) scratch.push_back('\t');
                    scratch += ents[k].text;
                }
            }
            scratch.push_back('\n');
            if (scratch.size() >= (1u << 20)) {
                write_str(out_fp, scratch);
                scratch.clear();
            }
        }
        write_str(out_fp, scratch);
    } else if (fmt == "tsv") {
        char numbuf[64];
        for (size_t d = 0; d < docs.size(); ++d) {
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            uint64_t did = doc_base_id + d;
            for (uint32_t i = s; i < e; ++i) {
                std::string tt = docs[d].substr(res.byte_starts[i], res.byte_ends[i] - res.byte_starts[i]);
                // Replace raw tabs/newlines inside token text to keep TSV strictly aligned
                for (char& ch : tt) {
                    if (ch == '\t' || ch == '\r' || ch == '\n') ch = ' ';
                }
                std::snprintf(numbuf, sizeof(numbuf), "%llu\t%u\t",
                              static_cast<unsigned long long>(did), i - s);
                scratch += numbuf;
                scratch += tt;
                if (has_tags) {
                    std::string lem = get_lemma(eng, tt, res.pos_ids[i], res.morph_ids[i], res.lemma_hashes[i]);
                    scratch.push_back('\t'); scratch += lem;
                    scratch.push_back('\t'); scratch += sci_lg_get_label(eng, 1, res.pos_ids[i]);
                    scratch.push_back('\t'); scratch += sci_lg_get_label(eng, 0, res.tag_ids[i]);
                    scratch.push_back('\t'); scratch += sci_lg_get_label(eng, 2, res.morph_ids[i]);
                    if (has_syntax) {
                        scratch.push_back('\t'); scratch += sci_lg_get_label(eng, 3, res.dep_ids[i]);
                        scratch.push_back('\t'); scratch += std::to_string(int32_t(i - s) + res.heads[i]);
                    } else {
                        scratch += "\t-\t-";
                    }
                } else {
                    scratch += "\t-\t-\t-\t-\t-\t-";
                }
                scratch.push_back('\t');
                scratch += has_ner ? iob_str[res.ent_iob[i] & 3] : "-";
                scratch.push_back('\n');
            }
            scratch.push_back('\n');
            if (scratch.size() >= (1u << 20)) {
                write_str(out_fp, scratch);
                scratch.clear();
            }
        }
        write_str(out_fp, scratch);
    } else {
        // table format
        for (size_t d = 0; d < docs.size(); ++d) {
            uint32_t s = res.doc_offsets[d], e = res.doc_offsets[d + 1];
            std::fprintf(out_fp, "=== Doc %llu (tok=%s, backend=%s, pipe=%s | tok=%.2fms, infer=%.2fms) ===\n",
                         static_cast<unsigned long long>(doc_base_id + d),
                         tok_name.c_str(), back_name.c_str(), pipe_name.c_str(),
                         res.tok_ms, res.infer_ms);
            std::fprintf(out_fp, "Text: %s\n", docs[d].c_str());
            if (has_ner) {
                auto ents = collect_entities(docs[d], res, s, e);
                std::fprintf(out_fp, "Entities:");
                for (const auto& en : ents) {
                    std::fprintf(out_fp, " [\"%s\" (%u:%u)]", en.text.c_str(), en.start_char, en.end_char);
                }
                std::fprintf(out_fp, "\n");
            }
            if (has_tags) {
                if (has_syntax) std::fprintf(out_fp, "%-18s %-18s %-7s %-6s %-12s %-5s %s\n",
                             "TOKEN", "LEMMA", "POS", "TAG", "DEP", "HEAD", "IOB");
                else std::fprintf(out_fp, "%-18s %-18s %-7s %-6s %s\n", "TOKEN", "LEMMA", "POS", "TAG", "MORPH");
                for (uint32_t i = s; i < e; ++i) {
                    std::string tt = docs[d].substr(res.byte_starts[i], res.byte_ends[i] - res.byte_starts[i]);
                    std::string lem = get_lemma(eng, tt, res.pos_ids[i], res.morph_ids[i], res.lemma_hashes[i]);
                    if (!has_syntax) {
                        std::fprintf(out_fp, "%-18s %-18s %-7s %-6s %s\n", tt.c_str(), lem.c_str(),
                                     sci_lg_get_label(eng, 1, res.pos_ids[i]), sci_lg_get_label(eng, 0, res.tag_ids[i]),
                                     sci_lg_get_label(eng, 2, res.morph_ids[i]));
                        continue;
                    }
                    std::fprintf(out_fp, "%-18s %-18s %-7s %-6s %-12s %-5d %s\n",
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
}

static int run_benchmark(
    SciLgEngine* eng,
    const std::string& bench_path,
    int32_t threads,
    int32_t reps,
    bool bench_all
) {
    std::vector<std::string> btexts =
        (bench_path.size() >= 5 && bench_path.substr(bench_path.size() - 5) == ".json")
            ? load_json_string_array(bench_path)
            : load_lines_file(bench_path, false);
    if (btexts.empty()) {
        std::fprintf(stderr, "No benchmark texts loaded from %s\n", bench_path.c_str());
        return 1;
    }
    const int32_t n_docs = static_cast<int32_t>(btexts.size());
    std::vector<const char*> ptrs(n_docs);
    std::vector<uint32_t> lens(n_docs);
    for (int32_t i = 0; i < n_docs; ++i) {
        ptrs[i] = btexts[i].c_str();
        lens[i] = static_cast<uint32_t>(btexts[i].size());
    }
    const bool has_gpu = (sci_lg_has_gpu(eng) != 0);
    const bool has_cuda = (sci_lg_has_cuda(eng) != 0);
    std::printf("Loaded %d docs from %s | threads=%d | GPU=%s | reps=%d\n",
                n_docs, bench_path.c_str(), threads, has_gpu ? "ROCm" : (has_cuda ? "CUDA" : "NO"), reps);

    // [1/3] Pure Native Tokenization
    std::printf("\n=== [1/3] Pure Native Tokenization ===\n");
    auto bench_tok = [&](int32_t tm, const char* tname, int32_t cache_on, const char* cname) {
        if (cache_on) {
            int32_t tot = 0;
            sci_lg_tokenize_batch(eng, tm, 1, n_docs, ptrs.data(), lens.data(), nullptr, nullptr, 0, &tot);
        }
        std::vector<double> ms_list;
        ms_list.reserve(reps);
        int32_t total_toks = 0;
        for (int32_t r = 0; r < reps; ++r) {
            auto a = std::chrono::steady_clock::now();
            sci_lg_tokenize_batch(eng, tm, cache_on, n_docs, ptrs.data(), lens.data(), nullptr, nullptr, 0, &total_toks);
            auto b = std::chrono::steady_clock::now();
            ms_list.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        }
        std::sort(ms_list.begin(), ms_list.end());
        double med = ms_list[ms_list.size() / 2];
        std::printf("  [TOK %2dT] %-5s %-4s : %7.2f ms | %10.0f tok/s (%d toks)\n",
                    threads, tname, cname, med, total_toks / (med / 1000.0), total_toks);
    };
    bench_tok(SCI_LG_TOK_PCRE2, "pcre2", 0, "cold");
    bench_tok(SCI_LG_TOK_PCRE2, "pcre2", 1, "warm");
    bench_tok(SCI_LG_TOK_FAST,  "fast",  0, "cold");
    bench_tok(SCI_LG_TOK_FAST,  "fast",  1, "warm");

    // Peak trackers
    struct PeakRec { double tps = 0.0; double ms = 0.0; std::string label; std::string cmd; };
    PeakRec e2e_full_peak{}, e2e_ner_peak{}, pure_full_peak{}, pure_ner_peak{};
    PeakRec e2e_tag_peak{}, pure_tag_peak{};

    // [2/3] Zero-Python Raw-Text E2E
    std::printf("\n=== [2/3] Zero-Python Raw-Text E2E (Tokenize + Infer) ===\n");
    std::vector<std::pair<int32_t, const char*>> e2e_backends = {
        {SCI_LG_BACKEND_CPU_FP32, "CPU_FP32"},
        {SCI_LG_BACKEND_CPU_INT8_ALL, "CPU_INT8_ALL"},
    };
    if (bench_all) e2e_backends.push_back({SCI_LG_BACKEND_CPU_INT8_MIXED, "CPU_INT8_MIXED"});
    if (has_gpu) {
        e2e_backends.push_back({SCI_LG_BACKEND_GPU_FP32, "GPU_FP32"});
        if (bench_all) e2e_backends.push_back({SCI_LG_BACKEND_GPU_FP16, "GPU_FP16"});
    }
    if (has_cuda) e2e_backends.push_back({SCI_LG_BACKEND_CUDA_FP32, "CUDA_FP32"});
    std::vector<std::pair<int32_t, const char*>> pipes = {
        {SCI_LG_PIPE_FULL, "FULL"},
        {SCI_LG_PIPE_NER_ONLY, "NER_ONLY"},
    };
    if (bench_all) pipes.push_back({SCI_LG_PIPE_SYNTAX, "SYNTAX"});
    if (bench_all || has_cuda) pipes.push_back({SCI_LG_PIPE_TAG_ONLY, "TAG_ONLY"});

    auto bench_e2e = [&](int32_t tm, const char* tname, int32_t be, const char* bname, int32_t pi, const char* pname) {
        SciLgTextResult warm{};
        if (sci_lg_run_texts(eng, tm, 1, be, pi, n_docs, ptrs.data(), lens.data(), &warm) != 0) {
            std::fprintf(stderr, "E2E error (%s/%s/%s): %s\n", tname, bname, pname, sci_lg_last_error(eng));
            return false;
        }
        sci_lg_free_text_result(&warm);
        std::vector<double> totals, toks, infs;
        totals.reserve(reps); toks.reserve(reps); infs.reserve(reps);
        int32_t n_toks = 0;
        for (int32_t r = 0; r < reps; ++r) {
            SciLgTextResult res{};
            if (sci_lg_run_texts(eng, tm, 1, be, pi, n_docs, ptrs.data(), lens.data(), &res) != 0) {
                std::fprintf(stderr, "E2E error (%s/%s/%s): %s\n", tname, bname, pname, sci_lg_last_error(eng));
                return false;
            }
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
        double tps = n_toks / (med / 1000.0);
        std::printf("  [E2E %2dT] %-5s %-14s %-8s : %7.2f ms | %10.0f tok/s (tok=%.2f, infer=%.2f)\n",
                    threads, tname, bname, pname, med, tps,
                    toks[toks.size() / 2], infs[infs.size() / 2]);
        std::string cmd = std::string("sci_lg.exe --tokenizer ") + tname +
                          " --backend " + backend_name(be) +
                          " --pipe " + pipe_name_str(pi) +
                          " --threads " + std::to_string(threads);
        std::string lbl = std::string(tname) + " + " + bname + " " + pname;
        if (pi == SCI_LG_PIPE_FULL && tps > e2e_full_peak.tps) e2e_full_peak = {tps, med, lbl, cmd};
        if (pi == SCI_LG_PIPE_NER_ONLY && tps > e2e_ner_peak.tps) e2e_ner_peak = {tps, med, lbl, cmd};
        if (pi == SCI_LG_PIPE_TAG_ONLY && tps > e2e_tag_peak.tps) e2e_tag_peak = {tps, med, lbl, cmd};
        return true;
    };

    for (auto [tm, tn] : {std::pair{SCI_LG_TOK_FAST, "fast"}, std::pair{SCI_LG_TOK_PCRE2, "pcre2"}}) {
        for (auto [pi, pn] : pipes) {
            for (auto [be, bn] : e2e_backends) {
                if (!bench_e2e(tm, tn, be, bn, pi, pn)) return 2;
            }
        }
    }

    // [3/3] Pure Inference Peak (Pre-tokenized Batch)
    std::printf("\n=== [3/3] Pure Inference Peak (Pre-tokenized Batch) ===\n");
    std::vector<uint32_t> offsets(size_t(n_docs) + 1, 0);
    int32_t total_toks = 0;
    sci_lg_tokenize_batch(eng, SCI_LG_TOK_FAST, 1, n_docs, ptrs.data(), lens.data(),
                          offsets.data(), nullptr, 0, &total_toks);
    std::vector<SciLgTokenSpan> spans(total_toks > 0 ? total_toks : 1);
    sci_lg_tokenize_batch(eng, SCI_LG_TOK_FAST, 1, n_docs, ptrs.data(), lens.data(),
                          offsets.data(), spans.data(), total_toks, &total_toks);

    std::vector<uint64_t> feats(size_t(total_toks) * 6);
    std::vector<uint64_t> orths(total_toks), lowers(total_toks);
    std::vector<int32_t> row_ids(total_toks);
    std::vector<uint8_t> is_space(total_toks);
    for (int32_t i = 0; i < total_toks; ++i) {
        const auto& sp = spans[i];
        feats[size_t(i) * 6 + 0] = sp.norm_h;
        feats[size_t(i) * 6 + 1] = sp.prefix_h;
        feats[size_t(i) * 6 + 2] = sp.suffix_h;
        feats[size_t(i) * 6 + 3] = sp.shape_h;
        feats[size_t(i) * 6 + 4] = sp.spacy;
        feats[size_t(i) * 6 + 5] = sp.is_space;
        orths[i]    = sp.orth_h;
        lowers[i]   = sp.lower_h;
        row_ids[i]  = sp.row_id;
        is_space[i] = sp.is_space;
    }
    spans.clear();
    spans.shrink_to_fit();

    std::vector<int32_t> out_tag(total_toks), out_pos(total_toks), out_morph(total_toks);
    std::vector<int32_t> out_heads(total_toks), out_deps(total_toks);
    std::vector<int8_t>  out_sents(total_toks);
    std::vector<uint8_t> out_iob(total_toks);
    std::vector<uint64_t> out_lem(total_toks);

    SciLgBatchInput bi{};
    bi.n_docs       = n_docs;
    bi.total_tokens = total_toks;
    bi.doc_offsets  = offsets.data();
    bi.feats        = feats.data();
    bi.orths        = orths.data();
    bi.lowers       = lowers.data();
    bi.row_ids      = row_ids.data();
    bi.is_space     = is_space.data();

    SciLgBatchOutput bo{};
    bo.tag_ids      = out_tag.data();
    bo.pos_ids      = out_pos.data();
    bo.morph_ids    = out_morph.data();
    bo.heads        = out_heads.data();
    bo.dep_ids      = out_deps.data();
    bo.sent_starts  = out_sents.data();
    bo.ent_iob      = out_iob.data();
    bo.lemma_hashes = out_lem.data();

    auto bench_pure = [&](int32_t be, const char* bname, int32_t pi, const char* pname) {
        SciLgTimings wt{};
        if (sci_lg_run_batch(eng, be, pi, &bi, &bo, &wt) != 0) {
            std::fprintf(stderr, "Pure bench error (%s/%s): %s\n", bname, pname, sci_lg_last_error(eng));
            return false;
        }
        std::vector<double> tot_ms, den_ms, xfer_ms, tr_ms;
        tot_ms.reserve(reps); den_ms.reserve(reps); xfer_ms.reserve(reps); tr_ms.reserve(reps);
        for (int32_t r = 0; r < reps; ++r) {
            SciLgTimings tm{};
            if (sci_lg_run_batch(eng, be, pi, &bi, &bo, &tm) != 0) {
                std::fprintf(stderr, "Pure bench error (%s/%s): %s\n", bname, pname, sci_lg_last_error(eng));
                return false;
            }
            tot_ms.push_back(tm.total_ms);
            den_ms.push_back(tm.dense_ms);
            xfer_ms.push_back(tm.h2d_d2h_ms);
            tr_ms.push_back(tm.transition_ms);
        }
        std::sort(tot_ms.begin(), tot_ms.end());
        std::sort(den_ms.begin(), den_ms.end());
        std::sort(xfer_ms.begin(), xfer_ms.end());
        std::sort(tr_ms.begin(), tr_ms.end());
        double med = tot_ms[tot_ms.size() / 2];
        double tps = total_toks / (med / 1000.0);
        std::printf("  [INF %2dT] %-14s %-8s : %7.2f ms | %10.0f tok/s (dense=%.2f, xfer=%.2f, trans=%.2f)\n",
                    threads, bname, pname, med, tps,
                    den_ms[den_ms.size() / 2], xfer_ms[xfer_ms.size() / 2], tr_ms[tr_ms.size() / 2]);
        std::string lbl = std::string(bname) + " " + pname;
        if (pi == SCI_LG_PIPE_FULL && tps > pure_full_peak.tps) pure_full_peak = {tps, med, lbl, ""};
        if (pi == SCI_LG_PIPE_NER_ONLY && tps > pure_ner_peak.tps) pure_ner_peak = {tps, med, lbl, ""};
        if (pi == SCI_LG_PIPE_TAG_ONLY && tps > pure_tag_peak.tps) pure_tag_peak = {tps, med, lbl, ""};
        return true;
    };

    for (auto [pi, pn] : pipes) {
        for (auto [be, bn] : e2e_backends) {
            if (!bench_pure(be, bn, pi, pn)) return 2;
        }
    }

    std::printf("\n=== Peak Throughput Summary ===\n");
    if (e2e_full_peak.tps > 0.0) {
        std::printf("  Fastest E2E  FULL     : %10.0f tok/s (%6.2f ms) | %s\n",
                    e2e_full_peak.tps, e2e_full_peak.ms, e2e_full_peak.label.c_str());
        std::printf("    Reproduce: %s --file <input.txt>\n", e2e_full_peak.cmd.c_str());
    }
    if (e2e_ner_peak.tps > 0.0) {
        std::printf("  Fastest E2E  NER_ONLY : %10.0f tok/s (%6.2f ms) | %s\n",
                    e2e_ner_peak.tps, e2e_ner_peak.ms, e2e_ner_peak.label.c_str());
        std::printf("    Reproduce: %s --file <input.txt>\n", e2e_ner_peak.cmd.c_str());
    }
    if (e2e_tag_peak.tps > 0.0) {
        std::printf("  Fastest E2E  TAG_ONLY : %10.0f tok/s (%6.2f ms) | %s\n",
                    e2e_tag_peak.tps, e2e_tag_peak.ms, e2e_tag_peak.label.c_str());
        std::printf("    Reproduce: %s --file <input.txt>\n", e2e_tag_peak.cmd.c_str());
    }
    if (pure_full_peak.tps > 0.0) {
        std::printf("  Fastest Pure FULL     : %10.0f tok/s (%6.2f ms) | %s\n",
                    pure_full_peak.tps, pure_full_peak.ms, pure_full_peak.label.c_str());
    }
    if (pure_ner_peak.tps > 0.0) {
        std::printf("  Fastest Pure NER_ONLY : %10.0f tok/s (%6.2f ms) | %s\n",
                    pure_ner_peak.tps, pure_ner_peak.ms, pure_ner_peak.label.c_str());
    }
    if (pure_tag_peak.tps > 0.0) {
        std::printf("  Fastest Pure TAG_ONLY : %10.0f tok/s (%6.2f ms) | %s\n",
                    pure_tag_peak.tps, pure_tag_peak.ms, pure_tag_peak.label.c_str());
    }
    return 0;
}

} // namespace

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    std::vector<std::string> args = get_utf8_args();
    CpuFeatures cpu = detect_cpu_features();

    std::string model_path = find_model_file(L"SCI_LG_MODEL", "sci_lg_native.bin");
    std::string idx_path   = find_model_file(L"SCI_LG_IDX", "sci_lg_key2row.idx");
    std::string vec_path   = find_vectors_file();
    std::string bench_path;

    std::string tok_name   = "fast"; // Route B default (fastest cold-cache, 100% parity)
    std::string back_name  = "auto"; // Default backend per pipeline
    std::string pipe_name  = "full";
    std::string fmt        = "auto";
    std::string file_path;
    std::string jsonl_path;
    std::string json_in_path;
    std::string text_field = "text";
    std::string output_path;

    int32_t threads    = cpu.logical_threads;
    int32_t batch_size = 2048;
    int32_t reps       = 5;
    bool use_cache     = true;
    bool use_stdin     = false;
    bool keep_empty    = false;
    bool no_gpu        = false;
    bool do_info       = false;
    bool do_bench      = false;
    bool bench_all     = false;
    bool show_stats    = false;
    bool quiet         = false;
    bool exact_preset  = false;
    std::vector<std::string> inline_texts;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need_val = [&](const char* flag) -> const std::string& {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--info")        do_info = true;
        else if (a == "--model")       model_path = need_val("--model");
        else if (a == "--idx")         idx_path = need_val("--idx");
        else if (a == "--vectors")     vec_path = need_val("--vectors");
        else if (a == "--tokenizer")   tok_name = need_val("--tokenizer");
        else if (a == "--cache")       use_cache = true;
        else if (a == "--no-cache")    use_cache = false;
        else if (a == "--backend")     back_name = need_val("--backend");
        else if (a == "--pipe")        pipe_name = need_val("--pipe");
        else if (a == "--exact")       exact_preset = true;
        else if (a == "--no-gpu")      no_gpu = true;
        else if (a == "--threads") {
            const std::string& v = need_val("--threads");
            threads = (v == "auto" || v == "0") ? cpu.logical_threads : std::max(1, std::atoi(v.c_str()));
        }
        else if (a == "--batch-size") {
            batch_size = std::max(0, std::atoi(need_val("--batch-size").c_str()));
        }
        else if (a == "--format")      fmt = need_val("--format");
        else if (a == "-o" || a == "--output") output_path = need_val("--output");
        else if (a == "--text")        inline_texts.push_back(need_val("--text"));
        else if (a == "-i" || a == "--input" || a == "--file") file_path = need_val("--file");
        else if (a == "--jsonl-in")    jsonl_path = need_val("--jsonl-in");
        else if (a == "--text-field")  text_field = need_val("--text-field");
        else if (a == "--json-in")     json_in_path = need_val("--json-in");
        else if (a == "--stdin" || a == "-") use_stdin = true;
        else if (a == "--keep-empty")  keep_empty = true;
        else if (a == "--stats")       show_stats = true;
        else if (a == "-q" || a == "--quiet") quiet = true;
        else if (a == "--bench")       do_bench = true;
        else if (a == "--bench-texts") { bench_path = need_val("--bench-texts"); do_bench = true; }
        else if (a == "--bench-all")   bench_all = true;
        else if (a == "--reps")        reps = std::max(1, std::atoi(need_val("--reps").c_str()));
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage();
            return 1;
        } else {
            inline_texts.push_back(a);
        }
    }

    if (exact_preset) {
        if (back_name != "auto" && back_name != "cpu_fp32") {
            std::fprintf(stderr, "--exact selects cpu_fp32. For other backends use --tokenizer pcre2.\n");
            return 1;
        }
        tok_name  = "pcre2";
        back_name = "cpu_fp32";
    }

    int32_t tok_mode = (tok_name == "fast")  ? SCI_LG_TOK_FAST :
                       (tok_name == "pcre2") ? SCI_LG_TOK_PCRE2 : -1;
    if (tok_mode < 0) {
        std::fprintf(stderr, "Invalid --tokenizer: %s (expected fast | pcre2)\n", tok_name.c_str());
        return 1;
    }

    int32_t pipeline = SCI_LG_PIPE_FULL;
    if (pipe_name == "full")          pipeline = SCI_LG_PIPE_FULL;
    else if (pipe_name == "ner_only") pipeline = SCI_LG_PIPE_NER_ONLY;
    else if (pipe_name == "syntax")   pipeline = SCI_LG_PIPE_SYNTAX;
    else if (pipe_name == "tag_only") pipeline = SCI_LG_PIPE_TAG_ONLY;
    else {
        std::fprintf(stderr, "Invalid --pipe: %s (expected full | ner_only | syntax | tag_only)\n", pipe_name.c_str());
        return 1;
    }

    if (fmt != "auto" && fmt != "table" && fmt != "json" && fmt != "jsonl" && fmt != "ents" && fmt != "tsv") {
        std::fprintf(stderr, "Invalid --format: %s (expected auto | table | json | jsonl | ents | tsv)\n", fmt.c_str());
        return 1;
    }

    const bool explicit_cuda = back_name == "cuda_fp32";
    const bool explicit_gpu = explicit_cuda || back_name == "gpu_fp32" || back_name == "gpu_fp16";
    if (no_gpu && explicit_gpu) {
        std::fprintf(stderr, "Conflict: --no-gpu cannot be combined with --backend %s\n", back_name.c_str());
        return 1;
    }

    bool need_gpu = false;
    if (do_info || do_bench) {
        need_gpu = !no_gpu;
    } else if (explicit_gpu) {
        need_gpu = true;
    } else if (back_name == "auto" && !no_gpu &&
               (pipeline == SCI_LG_PIPE_NER_ONLY || pipeline == SCI_LG_PIPE_TAG_ONLY)) {
        need_gpu = true;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Model file sci_lg_native.bin not found. Use --model <path> or set SCI_LG_MODEL.\n");
        return 1;
    }

    // Create engine (vec_path and idx_path may be empty -> resolved relative to model_path)
    SciLgEngine* eng = sci_lg_create(model_path.c_str(), vec_path.c_str(), idx_path.c_str(),
                                     threads, need_gpu ? 1 : 0);
    if (!eng) {
        std::fprintf(stderr, "Failed to initialize engine (model=%s, idx=%s, vectors=%s)\n",
                     model_path.c_str(),
                     idx_path.empty() ? "<relative>" : idx_path.c_str(),
                     vec_path.empty() ? "<relative>" : vec_path.c_str());
        return 1;
    }
    if (!sci_lg_has_tokenizer(eng)) {
        std::fprintf(stderr, "Model binary has no embedded tokenizer metadata. Re-run tools/export_model.py\n");
        sci_lg_destroy(eng);
        return 1;
    }

    const bool has_gpu = (sci_lg_has_gpu(eng) != 0);
    const bool has_cuda = (sci_lg_has_cuda(eng) != 0);

    // Resolve final backend
    int32_t backend = SCI_LG_BACKEND_CPU_INT8_ALL;
    if (back_name == "auto") {
        if (pipeline == SCI_LG_PIPE_TAG_ONLY && has_cuda) {
            backend = SCI_LG_BACKEND_CUDA_FP32;
        } else if (pipeline == SCI_LG_PIPE_NER_ONLY && has_gpu) {
            backend = SCI_LG_BACKEND_GPU_FP32;
        } else {
            backend = SCI_LG_BACKEND_CPU_INT8_ALL;
        }
        back_name = backend_name(backend);
    } else if (explicit_cuda) {
        backend = SCI_LG_BACKEND_CUDA_FP32;
    } else if (back_name == "cpu_fp32") {
        backend = SCI_LG_BACKEND_CPU_FP32;
    } else if (back_name == "cpu_int8" || back_name == "cpu_int8_all") {
        backend = SCI_LG_BACKEND_CPU_INT8_ALL;
        back_name = "cpu_int8";
    } else if (back_name == "cpu_int8_mixed") {
        backend = SCI_LG_BACKEND_CPU_INT8_MIXED;
    } else if (back_name == "gpu_fp32") {
        backend = SCI_LG_BACKEND_GPU_FP32;
    } else if (back_name == "gpu_fp16") {
        backend = SCI_LG_BACKEND_GPU_FP16;
    } else {
        std::fprintf(stderr, "Invalid --backend: %s\n", back_name.c_str());
        sci_lg_destroy(eng);
        return 1;
    }

    if (explicit_gpu && !(explicit_cuda ? has_cuda : has_gpu) && !do_info) {
        std::fprintf(stderr, "GPU backend '%s' is unavailable. Check %s.\n%s\n", back_name.c_str(),
                     explicit_cuda ? "sci_lg_cuda.dll and the NVIDIA driver" : "sci_lg_gpu.dll and ROCm",
                     sci_lg_last_error(eng));
        sci_lg_destroy(eng);
        return 2;
    }

    // --info self-check
    if (do_info) {
        std::string auto_bench = bench_path.empty() ? find_bench_file() : bench_path;
        std::printf("sci_lg.exe — Environment Self-Check\n");
        std::printf("  Model binary : %s\n", model_path.c_str());
        std::printf("  Hash index   : %s\n", idx_path.empty() ? "<resolved next to model>" : idx_path.c_str());
        std::printf("  Vectors      : %s\n", detect_vectors_label(vec_path).c_str());
        std::printf("  Bench corpus : %s\n", auto_bench.empty() ? "<not found>" : auto_bench.c_str());
        std::printf("  CPU threads  : %d (logical: %d)\n", threads, cpu.logical_threads);
        std::printf("  CPU ISA      : AVX-512F=%s, AVX-512-VNNI=%s\n",
                    cpu.avx512f ? "YES" : "NO", cpu.avx512vnni ? "YES" : "NO");
        std::printf("  AMD GPU      : %s\n", has_gpu ? "YES (ROCm HIP ready)" : "NO");
        std::printf("  NVIDIA GPU   : %s\n", has_cuda ? "YES (CUDA FP32 ready)" : "NO");
        std::printf("  Tokenizer    : embedded (fast FSM + PCRE2-JIT)\n");
        std::printf("  Default fast :\n");
        std::printf("    full / syntax : --tokenizer fast --backend cpu_int8 --threads %d\n", threads);
        std::printf("    tag_only      : --tokenizer fast --backend %s --threads %d\n",
                    has_cuda ? "cuda_fp32" : "cpu_int8", threads);
        std::printf("    ner_only      : --tokenizer fast --backend %s --threads %d\n",
                    has_gpu ? "gpu_fp32" : "cpu_int8", threads);
        sci_lg_destroy(eng);
        return 0;
    }

    // --bench / --bench-texts
    if (do_bench) {
        if (bench_path.empty()) bench_path = find_bench_file();
        if (bench_path.empty()) {
            std::fprintf(stderr, "No benchmark corpus found. Pass --bench-texts <path>.\n");
            sci_lg_destroy(eng);
            return 1;
        }
        int rc = run_benchmark(eng, bench_path, threads, reps, bench_all);
        sci_lg_destroy(eng);
        return rc;
    }

    const bool has_batch_source = !file_path.empty() || !jsonl_path.empty() || !json_in_path.empty() || use_stdin;
    if (!has_batch_source && inline_texts.empty()) {
        print_usage();
        sci_lg_destroy(eng);
        return 1;
    }

    if (fmt == "auto") {
        fmt = has_batch_source ? "jsonl" : "table";
    }

    // Open output stream with large buffer (pure UTF-8, no BOM)
    FILE* out_fp = stdout;
    bool close_out = false;
    std::vector<char> out_buf(1u << 20);
    if (!output_path.empty()) {
        out_fp = open_utf8(output_path, L"wb");
        if (!out_fp) {
            std::fprintf(stderr, "Failed to open output file: %s\n", output_path.c_str());
            sci_lg_destroy(eng);
            return 1;
        }
        std::setvbuf(out_fp, out_buf.data(), _IOFBF, out_buf.size());
        close_out = true;
    } else {
        std::setvbuf(stdout, out_buf.data(), _IOFBF, out_buf.size());
    }

    bool json_need_comma = false;
    if (fmt == "json") std::fwrite("[\n", 1, 2, out_fp);

    uint64_t total_docs = 0;
    uint64_t total_tokens = 0;
    double sum_tok_ms = 0.0;
    double sum_infer_ms = 0.0;
    const auto wall_t0 = std::chrono::steady_clock::now();

    std::vector<std::string> chunk;
    std::vector<const char*> ptrs;
    std::vector<uint32_t> lens;
    std::string write_scratch;
    int32_t exit_code = 0;

    auto flush_chunk = [&](bool is_stdin_flush) -> bool {
        if (chunk.empty()) return true;
        ptrs.resize(chunk.size());
        lens.resize(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i) {
            ptrs[i] = chunk[i].c_str();
            lens[i] = static_cast<uint32_t>(chunk[i].size());
        }
        SciLgTextResult res{};
        int32_t rc = sci_lg_run_texts(eng, tok_mode, use_cache ? 1 : 0, backend, pipeline,
                                      static_cast<int32_t>(chunk.size()), ptrs.data(), lens.data(), &res);
        if (rc != 0) {
            std::fprintf(stderr, "Execution failed (rc=%d): %s\n", rc, sci_lg_last_error(eng));
            exit_code = 2;
            chunk.clear();
            return false;
        }
        write_batch_output(out_fp, eng, fmt, tok_name, back_name, pipe_name,
                           pipeline, chunk, res, total_docs, json_need_comma, write_scratch);
        if (is_stdin_flush) std::fflush(out_fp);

        total_docs   += chunk.size();
        total_tokens += static_cast<uint64_t>(res.total_tokens);
        sum_tok_ms   += res.tok_ms;
        sum_infer_ms += res.infer_ms;
        sci_lg_free_text_result(&res);
        chunk.clear();
        return true;
    };

    auto push_doc = [&](std::string&& doc, bool from_stdin) -> bool {
        chunk.push_back(std::move(doc));
        if (batch_size > 0 && static_cast<int32_t>(chunk.size()) >= batch_size) {
            return flush_chunk(from_stdin);
        }
        return true;
    };

    // 1. Inline positional / --text docs
    for (auto& t : inline_texts) {
        if (!push_doc(std::move(t), false)) break;
    }

    // 2. --file plain text (streaming line by line)
    if (exit_code == 0 && !file_path.empty()) {
        FILE* fp = open_utf8(file_path, L"rb");
        if (!fp) {
            std::fprintf(stderr, "Failed to open input file: %s\n", file_path.c_str());
            exit_code = 1;
        } else {
            std::string line;
            bool first = true;
            while (read_line_fp(fp, line)) {
                if (first) { strip_bom(line); first = false; }
                if (!keep_empty && line.empty()) continue;
                if (!push_doc(std::move(line), false)) break;
            }
            std::fclose(fp);
        }
    }

    // 3. --jsonl-in (streaming line by line, extract --text-field)
    if (exit_code == 0 && !jsonl_path.empty()) {
        FILE* fp = open_utf8(jsonl_path, L"rb");
        if (!fp) {
            std::fprintf(stderr, "Failed to open JSONL file: %s\n", jsonl_path.c_str());
            exit_code = 1;
        } else {
            std::string line, val;
            bool first = true;
            uint64_t lineno = 0;
            while (read_line_fp(fp, line)) {
                ++lineno;
                if (first) { strip_bom(line); first = false; }
                if (line.empty()) {
                    if (keep_empty && !push_doc(std::string(), false)) break;
                    continue;
                }
                if (extract_json_string_field(line, text_field, val)) {
                    if (!keep_empty && val.empty()) continue;
                    if (!push_doc(std::move(val), false)) break;
                } else {
                    std::fprintf(stderr, "Warning: line %llu missing string field '%s'\n",
                                 static_cast<unsigned long long>(lineno), text_field.c_str());
                    if (keep_empty && !push_doc(std::string(), false)) break;
                }
            }
            std::fclose(fp);
        }
    }

    // 4. --json-in (JSON array of strings)
    if (exit_code == 0 && !json_in_path.empty()) {
        auto arr = load_json_string_array(json_in_path);
        if (arr.empty()) {
            std::fprintf(stderr, "Failed to load JSON string array (or empty): %s\n", json_in_path.c_str());
            exit_code = 1;
        } else {
            for (auto& s : arr) {
                if (!keep_empty && s.empty()) continue;
                if (!push_doc(std::move(s), false)) break;
            }
        }
    }

    // 5. --stdin (streaming)
    if (exit_code == 0 && use_stdin) {
        std::string line;
        bool first = true;
        while (read_line_fp(stdin, line)) {
            if (first) { strip_bom(line); first = false; }
            if (!keep_empty && line.empty()) continue;
            if (!push_doc(std::move(line), true)) break;
        }
    }

    if (exit_code == 0 && !chunk.empty()) {
        flush_chunk(use_stdin);
    }

    if (fmt == "json") {
        if (json_need_comma) std::fwrite("\n", 1, 1, out_fp);
        std::fwrite("]\n", 1, 2, out_fp);
    }

    std::fflush(out_fp);
    if (close_out) std::fclose(out_fp);

    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_t0).count();
    if (exit_code == 0 && !quiet && (show_stats || has_batch_source)) {
        double tps = (wall_ms > 0.0) ? (total_tokens / (wall_ms / 1000.0)) : 0.0;
        std::fprintf(stderr,
            "[sci_lg] docs=%llu tokens=%llu | tok=%s backend=%s pipe=%s threads=%d | "
            "tok=%.2fms infer=%.2fms wall=%.2fms (%.0f tok/s)\n",
            static_cast<unsigned long long>(total_docs),
            static_cast<unsigned long long>(total_tokens),
            tok_name.c_str(), back_name.c_str(), pipe_name.c_str(), threads,
            sum_tok_ms, sum_infer_ms, wall_ms, tps);
    }

    sci_lg_destroy(eng);
    return exit_code;
}
