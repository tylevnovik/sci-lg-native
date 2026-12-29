#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "sci_lg_model.hpp"
#include "sci_lg_kernels.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace scilg {

static std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), len);
    return w;
}

static bool file_exists_utf8(const std::string& path) {
    if (path.empty()) return false;
    std::wstring wp = utf8_to_wide(path.c_str());
    DWORD attr = GetFileAttributesW(wp.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static bool is_abs_path(const std::string& p) {
    if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':') return true;
    if (p.size() >= 2 && (p[0] == '\\' || p[0] == '/') && (p[1] == '\\' || p[1] == '/')) return true;
    if (!p.empty() && (p[0] == '/' || p[0] == '\\')) return true;
    return false;
}

static std::string dirname_of(const char* path) {
    if (!path || !*path) return {};
    std::string s(path);
    size_t pos = s.find_last_of("\\/");
    if (pos == std::string::npos) return {};
    return s.substr(0, pos);
}

static std::string resolve_sibling_path(const char* model_bin_path, const std::string& rel_or_abs) {
    if (rel_or_abs.empty()) return rel_or_abs;
    if (is_abs_path(rel_or_abs)) return rel_or_abs;
    std::string dir = dirname_of(model_bin_path);
    if (!dir.empty()) {
        std::string cand = dir + "\\" + rel_or_abs;
        if (file_exists_utf8(cand)) return cand;
    }
    return rel_or_abs;
}

bool MappedFile::open_readonly(const char* path, std::string& err) {
    close();
    std::wstring wp = utf8_to_wide(path);
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = std::string("CreateFileW failed for: ") + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) {
        CloseHandle(h);
        err = std::string("GetFileSizeEx failed for: ") + path;
        return false;
    }
    HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        CloseHandle(h);
        err = std::string("CreateFileMappingW failed for: ") + path;
        return false;
    }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) {
        CloseHandle(m);
        CloseHandle(h);
        err = std::string("MapViewOfFile failed for: ") + path;
        return false;
    }
    handle = h;
    mapping = m;
    data = static_cast<const uint8_t*>(p);
    size = static_cast<size_t>(sz.QuadPart);
    return true;
}

void MappedFile::close() {
    if (data) { UnmapViewOfFile(const_cast<uint8_t*>(data)); data = nullptr; }
    if (mapping) { CloseHandle(static_cast<HANDLE>(mapping)); mapping = nullptr; }
    if (handle) { CloseHandle(static_cast<HANDLE>(handle)); handle = nullptr; }
    size = 0;
}

// ============================================================================
// Minimal JSON parser (zero external deps)
// ============================================================================
namespace {

struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double n = 0.0;
    int64_t i = 0;
    uint64_t u = 0;
    bool is_int = false;
    bool is_neg = false;
    std::string s;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal& at(const std::string& k) const {
        static const JsonVal empty;
        auto it = obj.find(k);
        return it == obj.end() ? empty : it->second;
    }
    int64_t as_i64() const { return is_int ? i : static_cast<int64_t>(n); }
    uint64_t as_u64() const {
        if (type == String) return std::strtoull(s.c_str(), nullptr, 10);
        if (is_int) return is_neg ? static_cast<uint64_t>(i) : u;
        return static_cast<uint64_t>(n);
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (p + 4 > end) return false;
        out = 0;
        for (int k = 0; k < 4; ++k) {
            char c = *p++;
            out <<= 4;
            if (c >= '0' && c <= '9') out |= (c - '0');
            else if (c >= 'a' && c <= 'f') out |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= (c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 2 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse(JsonVal& v) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            v.type = JsonVal::String;
            return parse_string(v.s);
        } else if (c == '{') {
            ++p;
            v.type = JsonVal::Object;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal val;
                if (!parse(val)) return false;
                v.obj.emplace(std::move(k), std::move(val));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        } else if (c == '[') {
            ++p;
            v.type = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal elem;
                if (!parse(elem)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        } else if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; v.type = JsonVal::Bool; v.b = true; return true;
        } else if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; v.type = JsonVal::Bool; v.b = false; return true;
        } else if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; v.type = JsonVal::Null; return true;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            bool is_float = false;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') { is_float = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_float = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num(start, p - start);
            v.type = JsonVal::Number;
            if (!is_float) {
                v.is_int = true;
                if (num[0] == '-') {
                    v.is_neg = true;
                    v.i = std::strtoll(num.c_str(), nullptr, 10);
                    v.u = static_cast<uint64_t>(v.i);
                    v.n = static_cast<double>(v.i);
                } else {
                    v.is_neg = false;
                    v.u = std::strtoull(num.c_str(), nullptr, 10);
                    v.i = static_cast<int64_t>(v.u);
                    v.n = static_cast<double>(v.u);
                }
            } else {
                v.is_int = false;
                v.n = std::strtod(num.c_str(), nullptr);
                v.i = static_cast<int64_t>(v.n);
            }
            return true;
        }
        return false;
    }
};

} // namespace

bool ModelData::load(const char* model_bin_path, const char* vectors_path, const char* idx_path, std::string& err) {
    if (!model_file.open_readonly(model_bin_path, err)) return false;
    if (model_file.size < 64 || std::memcmp(model_file.data, "SCILGN01", 8) != 0) {
        err = "Invalid model binary magic (expected SCILGN01)";
        return false;
    }
    uint64_t json_len = 0, blob_offset = 0, blob_len = 0;
    std::memcpy(&json_len, model_file.data + 8, 8);
    std::memcpy(&blob_offset, model_file.data + 16, 8);
    std::memcpy(&blob_len, model_file.data + 24, 8);
    if (64 + json_len > model_file.size || blob_offset + blob_len > model_file.size) {
        err = "Corrupt model binary header";
        return false;
    }

    JsonParser jp{
        reinterpret_cast<const char*>(model_file.data + 64),
        reinterpret_cast<const char*>(model_file.data + 64 + json_len)
    };
    JsonVal root;
    if (!jp.parse(root) || root.type != JsonVal::Object) {
        err = "Failed to parse model manifest JSON";
        return false;
    }

    const uint8_t* blob = model_file.data + blob_offset;
    const auto& tensors = root.at("tensors");
    auto get_f32 = [&](const std::string& name) -> const float* {
        const auto& t = tensors.at(name);
        if (t.type != JsonVal::Object) return nullptr;
        size_t off = static_cast<size_t>(t.at("offset").as_i64());
        return reinterpret_cast<const float*>(blob + off);
    };
    auto get_u8 = [&](const std::string& name) -> const uint8_t* {
        const auto& t = tensors.at(name);
        if (t.type != JsonVal::Object) return nullptr;
        size_t off = static_cast<size_t>(t.at("offset").as_i64());
        return blob + off;
    };

    // Map vectors (auto-detect SCIVPI8 pre-projected INT8 vs raw FP32 .npy)
    std::string vpath;
    if (vectors_path && *vectors_path) {
        vpath = vectors_path;
    } else {
        vpath = resolve_sibling_path(model_bin_path, root.at("vectors_path").s);
        if (!file_exists_utf8(vpath)) {
            std::string c1 = resolve_sibling_path(model_bin_path, "sci_lg_vectors_proj_i8.bin");
            std::string c2 = resolve_sibling_path(model_bin_path, "sci_lg_vectors.bin");
            if (file_exists_utf8(c1)) vpath = c1;
            else if (file_exists_utf8(c2)) vpath = c2;
        }
    }
    vectors_data_offset = static_cast<size_t>(root.at("vectors_data_offset").as_i64());
    vectors_rows = static_cast<int32_t>(root.at("vectors_rows").as_i64());
    vectors_cols = static_cast<int32_t>(root.at("vectors_cols").as_i64());
    if (!vectors_file.open_readonly(vpath.c_str(), err)) return false;

    if (vectors_file.size >= 64 && std::memcmp(vectors_file.data, "SCIVPI8\0", 8) == 0) {
        uint32_t ver = 0, rows = 0, dim = 0, flags = 0;
        uint64_t main_q_off = 0, main_s_off = 0, ner_q_off = 0, ner_s_off = 0;
        std::memcpy(&ver,        vectors_file.data + 8,  4);
        std::memcpy(&rows,       vectors_file.data + 12, 4);
        std::memcpy(&dim,        vectors_file.data + 16, 4);
        std::memcpy(&flags,      vectors_file.data + 20, 4);
        std::memcpy(&main_q_off, vectors_file.data + 24, 8);
        std::memcpy(&main_s_off, vectors_file.data + 32, 8);
        std::memcpy(&ner_q_off,  vectors_file.data + 40, 8);
        std::memcpy(&ner_s_off,  vectors_file.data + 48, 8);
        if (ver != 1 || dim != 96 || (flags & 3u) != 3u) {
            err = "Invalid SCIVPI8 pre-projected vectors header";
            return false;
        }
        size_t q_bytes = size_t(rows) * 96;
        size_t s_bytes = size_t(rows) * sizeof(float);
        if (main_q_off + q_bytes > vectors_file.size ||
            main_s_off + s_bytes > vectors_file.size ||
            ner_q_off  + q_bytes > vectors_file.size ||
            ner_s_off  + s_bytes > vectors_file.size) {
            err = "SCIVPI8 vectors file truncated";
            return false;
        }
        vectors_proj_i8 = true;
        vectors         = nullptr;
        vectors_rows    = static_cast<int32_t>(rows);
        vectors_cols    = 96;
        vectors_main_q  = reinterpret_cast<const int8_t*>(vectors_file.data + main_q_off);
        vectors_main_s  = reinterpret_cast<const float*>(vectors_file.data + main_s_off);
        vectors_ner_q   = reinterpret_cast<const int8_t*>(vectors_file.data + ner_q_off);
        vectors_ner_s   = reinterpret_cast<const float*>(vectors_file.data + ner_s_off);
    } else {
        size_t expected_vbytes = vectors_data_offset + size_t(vectors_rows) * size_t(vectors_cols) * sizeof(float);
        if (vectors_file.size < expected_vbytes) {
            err = "Vectors file too small";
            return false;
        }
        vectors_proj_i8 = false;
        vectors = reinterpret_cast<const float*>(vectors_file.data + vectors_data_offset);
    }

    // Map compact hash index
    std::string ipath = (idx_path && *idx_path)
        ? std::string(idx_path)
        : resolve_sibling_path(model_bin_path, root.at("idx_path").s);
    idx_buckets = static_cast<uint32_t>(root.at("idx_buckets").as_i64());
    idx_keys_count = static_cast<uint32_t>(root.at("idx_keys").as_i64());
    if (!idx_file.open_readonly(ipath.c_str(), err)) return false;
    size_t off_bytes = size_t(idx_buckets + 1) * sizeof(uint32_t);
    size_t key_bytes = size_t(idx_keys_count) * sizeof(uint64_t);
    size_t row_bytes = size_t(idx_keys_count) * sizeof(uint32_t);
    if (idx_file.size < off_bytes + key_bytes + row_bytes) {
        err = "Hash index file too small";
        return false;
    }
    idx_offsets = reinterpret_cast<const uint32_t*>(idx_file.data);
    idx_keys    = reinterpret_cast<const uint64_t*>(idx_file.data + off_bytes);
    idx_rows    = reinterpret_cast<const uint32_t*>(idx_file.data + off_bytes + key_bytes);

    // Labels
    auto load_str_vec = [&](const char* key, std::vector<std::string>& out) {
        const auto& a = root.at(key).arr;
        out.reserve(a.size());
        for (const auto& x : a) out.push_back(x.s);
    };
    auto load_u64_vec = [&](const char* key, std::vector<uint64_t>& out) {
        const auto& a = root.at(key).arr;
        out.reserve(a.size());
        for (const auto& x : a) out.push_back(x.as_u64());
    };
    load_str_vec("tag_labels", tag_labels);
    load_u64_vec("tag_hashes", tag_hashes);
    load_str_vec("pos_labels", pos_labels);
    load_u64_vec("pos_hashes", pos_hashes);
    load_str_vec("morph_labels", morph_labels);
    load_u64_vec("morph_hashes", morph_hashes);
    load_str_vec("dep_labels", dep_labels);
    load_u64_vec("dep_hashes", dep_hashes);
    load_str_vec("lemma_strings", lemma_strings);
    dep_root_id = static_cast<int32_t>(root.at("dep_root_id").as_i64());
    dep_subtok_id = static_cast<int32_t>(root.at("dep_subtok_id").as_i64());

    // AttributeRuler rules
    ar_by_tag.assign(tag_labels.size() + 1, {});
    for (const auto& r : root.at("ar_rules_1").arr) {
        ArRule1 x{};
        x.rule_id       = static_cast<int32_t>(r.arr[0].as_i64());
        x.tag_id        = static_cast<int32_t>(r.arr[1].as_i64());
        x.lower_hash    = r.arr[2].as_u64();
        x.has_is_space  = static_cast<int8_t>(r.arr[3].as_i64());
        x.is_space_val  = static_cast<int8_t>(r.arr[4].as_i64());
        x.has_pos       = static_cast<int8_t>(r.arr[5].as_i64());
        x.out_pos_id    = static_cast<int32_t>(r.arr[6].as_i64());
        x.has_morph     = static_cast<int8_t>(r.arr[7].as_i64());
        x.out_morph_id  = static_cast<int32_t>(r.arr[8].as_i64());
        x.has_lemma     = static_cast<int8_t>(r.arr[9].as_i64());
        x.out_lemma_sid = static_cast<int32_t>(r.arr[10].as_i64());
        x.out_lemma_hash= r.arr[11].as_u64();
        x.has_tag       = static_cast<int8_t>(r.arr[12].as_i64());
        x.out_tag_id    = static_cast<int32_t>(r.arr[13].as_i64());
        ar_rules_1_all.push_back(x);
        size_t bucket = (x.tag_id >= 0 && size_t(x.tag_id) < tag_labels.size())
                        ? size_t(x.tag_id) : tag_labels.size();
        ar_by_tag[bucket].push_back(x);
    }
    for (const auto& r : root.at("ar_rules_2").arr) {
        ArRule2 x{};
        x.rule_id         = static_cast<int32_t>(r.arr[0].as_i64());
        x.target_idx      = static_cast<int32_t>(r.arr[1].as_i64());
        x.t0_tag_id       = static_cast<int32_t>(r.arr[2].as_i64());
        x.t0_lower_hash   = r.arr[3].as_u64();
        x.t0_has_is_space = static_cast<int8_t>(r.arr[4].as_i64());
        x.t0_is_space_val = static_cast<int8_t>(r.arr[5].as_i64());
        x.t1_tag_id       = static_cast<int32_t>(r.arr[6].as_i64());
        x.t1_lower_hash   = r.arr[7].as_u64();
        x.t1_has_is_space = static_cast<int8_t>(r.arr[8].as_i64());
        x.t1_is_space_val = static_cast<int8_t>(r.arr[9].as_i64());
        x.has_pos         = static_cast<int8_t>(r.arr[10].as_i64());
        x.out_pos_id      = static_cast<int32_t>(r.arr[11].as_i64());
        x.has_morph       = static_cast<int8_t>(r.arr[12].as_i64());
        x.out_morph_id    = static_cast<int32_t>(r.arr[13].as_i64());
        x.has_lemma       = static_cast<int8_t>(r.arr[14].as_i64());
        x.out_lemma_sid   = static_cast<int32_t>(r.arr[15].as_i64());
        x.out_lemma_hash  = r.arr[16].as_u64();
        ar_rules_2.push_back(x);
    }
    is_base_form = get_u8("ar.is_base_form");

    // Lemmatizer tables
    for (const auto& lt : root.at("lemmatizer").arr) {
        LemmaPosTable tbl;
        tbl.pos = lt.at("pos").s;
        for (const auto& rp : lt.at("rules").arr) {
            tbl.rules.emplace_back(rp.arr[0].s, rp.arr[1].s);
        }
        for (const auto& kv : lt.at("exc").obj) {
            tbl.exc.emplace(kv.first, kv.second.s);
        }
        for (const auto& w : lt.at("index").arr) {
            tbl.index_words.push_back(w.s);
        }
        std::sort(tbl.index_words.begin(), tbl.index_words.end());
        lemma_pos_to_idx[tbl.pos] = static_cast<int32_t>(lemma_tables.size());
        lemma_tables.push_back(std::move(tbl));
    }

    // Helper to load a Tok2Vec block
    auto load_t2v = [&](const char* prefix, const char* meta_key, int32_t embed_in, Tok2VecWeights& dst) {
        const auto& meta = root.at(meta_key).arr;
        dst.n_tables = static_cast<int32_t>(meta.size());
        for (int32_t i = 0; i < dst.n_tables; ++i) {
            dst.tables[i].col  = static_cast<int32_t>(meta[i].at("col").as_i64());
            dst.tables[i].seed = static_cast<uint32_t>(meta[i].at("seed").as_i64());
            dst.tables[i].rows = static_cast<int32_t>(meta[i].at("rows").as_i64());
            dst.tables[i].dim  = 96;
            dst.tables[i].E    = get_f32(std::string(prefix) + ".emb." + std::to_string(i));
        }
        const float* sw = get_f32(std::string(prefix) + ".static_w");
        pack_linear_fp32(dst.static_w_f32, sw, nullptr, 96, 200);
        pack_linear_int8(dst.static_w_i8,  sw, nullptr, 96, 200);

        const float* emw = get_f32(std::string(prefix) + ".embed_maxout_w");
        const float* emb = get_f32(std::string(prefix) + ".embed_maxout_b");
        pack_linear_fp32(dst.embed_maxout_f32, emw, emb, 288, embed_in);
        pack_linear_int8(dst.embed_maxout_i8,  emw, emb, 288, embed_in);
        dst.embed_ln_g = get_f32(std::string(prefix) + ".embed_ln_g");
        dst.embed_ln_b = get_f32(std::string(prefix) + ".embed_ln_b");

        for (int i = 0; i < 4; ++i) {
            std::string lp = std::string(prefix) + ".cnn." + std::to_string(i);
            const float* cw = get_f32(lp + ".w");
            const float* cb = get_f32(lp + ".b");
            pack_linear_fp32(dst.cnn_f32[i], cw, cb, 288, 288);
            pack_linear_int8(dst.cnn_i8[i],  cw, cb, 288, 288);
            dst.cnn_ln_g[i] = get_f32(lp + ".ln_g");
            dst.cnn_ln_b[i] = get_f32(lp + ".ln_b");
        }
    };

    load_t2v("t2v", "t2v_emb_meta", 672, t2v_main);
    load_t2v("ner_t2v", "ner_t2v_emb_meta", 480, t2v_ner);
    if (vectors_proj_i8) {
        t2v_main.static_proj_q = vectors_main_q;
        t2v_main.static_proj_s = vectors_main_s;
        t2v_ner.static_proj_q  = vectors_ner_q;
        t2v_ner.static_proj_s  = vectors_ner_s;
    }

    // Tagger
    pack_linear_fp32(tagger_f32, get_f32("tagger.w"), get_f32("tagger.b"), 49, 96);
    pack_linear_int8(tagger_i8,  get_f32("tagger.w"), get_f32("tagger.b"), 49, 96);

    // Parser
    pack_linear_fp32(parser_t2v_f32, get_f32("parser.t2v_w"), get_f32("parser.t2v_b"), 128, 96);
    pack_linear_int8(parser_t2v_i8,  get_f32("parser.t2v_w"), get_f32("parser.t2v_b"), 128, 96);
    pack_linear_fp32(parser_pre_f32, get_f32("parser.pre_w"), nullptr, 3072, 128);
    pack_linear_int8(parser_pre_i8,  get_f32("parser.pre_w"), nullptr, 3072, 128);
    parser_pre_b   = get_f32("parser.pre_b");
    parser_pre_pad = get_f32("parser.pre_pad");
    pack_linear_fp32(parser_up_f32,  get_f32("parser.up_w"),  get_f32("parser.up_b"), 90, 128);
    pack_linear_int8(parser_up_i8,   get_f32("parser.up_w"),  get_f32("parser.up_b"), 90, 128);

    const auto& pm = root.at("parser_moves").arr;
    for (size_t i = 0; i < 90 && i < pm.size(); ++i) {
        parser_moves[i].move_type     = static_cast<int32_t>(pm[i].arr[0].as_i64());
        parser_moves[i].label_id      = static_cast<int32_t>(pm[i].arr[1].as_i64());
        parser_moves[i].is_decorated  = static_cast<int32_t>(pm[i].arr[2].as_i64());
        parser_moves[i].base_label_id = static_cast<int32_t>(pm[i].arr[3].as_i64());
        parser_moves[i].head_label_id = static_cast<int32_t>(pm[i].arr[4].as_i64());
    }

    // NER
    pack_linear_fp32(ner_t2v_f32, get_f32("ner.t2v_w"), get_f32("ner.t2v_b"), 128, 96);
    pack_linear_int8(ner_t2v_i8,  get_f32("ner.t2v_w"), get_f32("ner.t2v_b"), 128, 96);
    pack_linear_fp32(ner_pre_f32, get_f32("ner.pre_w"), nullptr, 1152, 128);
    pack_linear_int8(ner_pre_i8,  get_f32("ner.pre_w"), nullptr, 1152, 128);
    ner_pre_b   = get_f32("ner.pre_b");
    ner_pre_pad = get_f32("ner.pre_pad");
    pack_linear_fp32(ner_up_f32,  get_f32("ner.up_w"),  get_f32("ner.up_b"), 6, 128);
    pack_linear_int8(ner_up_i8,   get_f32("ner.up_w"),  get_f32("ner.up_b"), 6, 128);

    const auto& nm = root.at("ner_moves").arr;
    for (size_t i = 0; i < 6 && i < nm.size(); ++i) {
        ner_moves[i].move_type  = static_cast<int32_t>(nm[i].arr[0].as_i64());
        ner_moves[i].label_hash = nm[i].arr[1].as_u64();
    }

    // Load native tokenizer metadata & Unicode tables (optional for backwards compat)
    const auto& tok_j = root.at("tokenizer");
    const auto& uni_j = root.at("unicode_tables");
    if (tok_j.type == JsonVal::Object && uni_j.type == JsonVal::Object) {
        tok.prefix_pcre2 = tok_j.at("prefix_pcre2").s;
        tok.suffix_pcre2 = tok_j.at("suffix_pcre2").s;
        tok.infix_pcre2  = tok_j.at("infix_pcre2").s;

        for (const auto& kv : root.at("symbols_by_str").obj) {
            tok.symbols_by_str.emplace(kv.first, kv.second.as_u64());
        }
        for (const auto& kv : root.at("base_norms").obj) {
            tok.base_norms.emplace(kv.first, kv.second.s);
        }

        auto load_ranges = [](const JsonVal& a, std::vector<CodepointRange>& dst) {
            dst.reserve(a.arr.size());
            for (const auto& r : a.arr) {
                dst.push_back({static_cast<uint32_t>(r.arr[0].as_u64()),
                               static_cast<uint32_t>(r.arr[1].as_u64())});
            }
        };
        load_ranges(uni_j.at("alpha_ranges"), tok.alpha_ranges);
        load_ranges(uni_j.at("upper_ranges"), tok.upper_ranges);
        load_ranges(uni_j.at("lower_ranges"), tok.lower_ranges);
        load_ranges(uni_j.at("digit_ranges"), tok.digit_ranges);
        load_ranges(uni_j.at("space_ranges"), tok.space_ranges);
        load_ranges(uni_j.at("cased_ranges"), tok.cased_ranges);
        load_ranges(uni_j.at("case_ignorable_ranges"), tok.case_ignorable_ranges);
        for (const auto& kv : uni_j.at("upper_to_lower").arr) {
            tok.upper_to_lower.emplace(static_cast<uint32_t>(kv.arr[0].as_u64()),
                                       static_cast<uint32_t>(kv.arr[1].as_u64()));
        }

        load_ranges(tok_j.at("icon_ranges"), tok.icon_ranges);
        load_ranges(tok_j.at("cc_alpha_lower_ranges"), tok.cc_alpha_lower_ranges);
        load_ranges(tok_j.at("cc_alpha_upper_ranges"), tok.cc_alpha_upper_ranges);
        load_ranges(tok_j.at("cc_alpha_ranges"), tok.cc_alpha_ranges);
        for (const auto& s : tok_j.at("currencies").arr) tok.currencies.push_back(s.s);
        for (const auto& s : tok_j.at("units").arr) tok.units.push_back(s.s);
        for (const auto& q : tok_j.at("quote_cps").arr) {
            tok.quote_cps.push_back(static_cast<uint32_t>(q.as_u64()));
        }
        std::sort(tok.quote_cps.begin(), tok.quote_cps.end());
        tok.build_ascii_lut();

        // Precompute features for all 1,367 special tokenizer exceptions
        for (const auto& kv : tok_j.at("exceptions").obj) {
            uint64_t key = tok.spacy_hash(kv.first.data(), kv.first.size());
            std::vector<ExceptionToken> parts;
            parts.reserve(kv.second.arr.size());
            for (const auto& item : kv.second.arr) {
                ExceptionToken et;
                et.orth = item.at("orth").s;
                const auto& nj = item.at("norm");
                if (nj.type == JsonVal::String) et.norm = nj.s;
                CachedLexToken ct;
                tok.compute_token_features(et.orth.data(), et.orth.size(), ct, this);
                et.orth_h   = ct.orth_h;
                et.prefix_h = ct.prefix_h;
                et.suffix_h = ct.suffix_h;
                et.shape_h  = ct.shape_h;
                et.lower_h  = ct.lower_h;
                et.is_space = ct.is_space;
                et.row_id   = ct.row_id;
                et.norm_h   = !et.norm.empty()
                              ? tok.spacy_hash(et.norm.data(), et.norm.size())
                              : ct.norm_h;
                parts.push_back(std::move(et));
            }
            tok.exceptions.emplace(key, std::move(parts));
        }
        tok.loaded = true;
    }

    return true;
}

} // namespace scilg
