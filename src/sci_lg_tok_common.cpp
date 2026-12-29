#include "sci_lg_tokenizer.hpp"
#include "sci_lg_model.hpp"

#include <algorithm>
#include <cstring>

namespace scilg {

// Austin Appleby's MurmurHash64A (public domain, exact match for murmurhash.mrmr.hash64)
uint64_t murmurhash64a(const void* key, int len, uint64_t seed) noexcept {
    const uint64_t m = 0xc6a4a7935bd1e995ULL;
    const int r = 47;
    uint64_t h = seed ^ (static_cast<uint64_t>(len) * m);
    const uint64_t* data = static_cast<const uint64_t*>(key);
    const uint64_t* end = data + (len / 8);

    while (data != end) {
        uint64_t k;
        std::memcpy(&k, data++, sizeof(k));
        k *= m;
        k ^= k >> r;
        k *= m;
        h ^= k;
        h *= m;
    }

    const unsigned char* data2 = reinterpret_cast<const unsigned char*>(data);
    switch (len & 7) {
        case 7: h ^= uint64_t(data2[6]) << 48; [[fallthrough]];
        case 6: h ^= uint64_t(data2[5]) << 40; [[fallthrough]];
        case 5: h ^= uint64_t(data2[4]) << 32; [[fallthrough]];
        case 4: h ^= uint64_t(data2[3]) << 24; [[fallthrough]];
        case 3: h ^= uint64_t(data2[2]) << 16; [[fallthrough]];
        case 2: h ^= uint64_t(data2[1]) << 8;  [[fallthrough]];
        case 1: h ^= uint64_t(data2[0]);
                h *= m;
    }
    h ^= h >> r;
    h *= m;
    h ^= h >> r;
    return h;
}

static inline bool in_ranges(const std::vector<CodepointRange>& ranges, uint32_t cp) noexcept {
    size_t lo = 0, hi = ranges.size();
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (cp < ranges[mid].lo) hi = mid;
        else if (cp > ranges[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

void TokenizerData::build_ascii_lut() {
    for (uint32_t c = 0; c < 128; ++c) {
        uint8_t f = 0;
        if (in_ranges(alpha_ranges, c)) f |= 1;
        if (in_ranges(upper_ranges, c)) f |= 2;
        if (in_ranges(lower_ranges, c)) f |= 4;
        if (in_ranges(digit_ranges, c)) f |= 8;
        if (in_ranges(space_ranges, c)) f |= 16;
        if (std::binary_search(quote_cps.begin(), quote_cps.end(), c)) f |= 32;
        ascii_flags[c] = f;
    }
}

bool TokenizerData::is_alpha(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 1) != 0) : in_ranges(alpha_ranges, cp);
}
bool TokenizerData::is_upper(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 2) != 0) : in_ranges(upper_ranges, cp);
}
bool TokenizerData::is_lower(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 4) != 0) : in_ranges(lower_ranges, cp);
}
bool TokenizerData::is_digit(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 8) != 0) : in_ranges(digit_ranges, cp);
}
bool TokenizerData::is_space(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 16) != 0) : in_ranges(space_ranges, cp);
}
bool TokenizerData::is_quote(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 32) != 0)
                      : std::binary_search(quote_cps.begin(), quote_cps.end(), cp);
}
bool TokenizerData::is_icon(uint32_t cp) const noexcept {
    if (cp < 128) return false;
    return in_ranges(icon_ranges, cp);
}
bool TokenizerData::is_cc_alpha(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 1) != 0) : in_ranges(cc_alpha_ranges, cp);
}
bool TokenizerData::is_cc_alpha_lower(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 4) != 0) : in_ranges(cc_alpha_lower_ranges, cp);
}
bool TokenizerData::is_cc_alpha_upper(uint32_t cp) const noexcept {
    return (cp < 128) ? ((ascii_flags[cp] & 2) != 0) : in_ranges(cc_alpha_upper_ranges, cp);
}

uint32_t TokenizerData::to_lower_cp(uint32_t cp) const noexcept {
    if (cp < 128) return (cp >= 'A' && cp <= 'Z') ? (cp + 32) : cp;
    auto it = upper_to_lower.find(cp);
    return (it != upper_to_lower.end()) ? it->second : cp;
}

void TokenizerData::append_lower(std::string& dst, const char* text, size_t len,
                                 size_t start, size_t end, uint32_t cp) const {
    if (cp == 0x0130) { // LATIN CAPITAL LETTER I WITH DOT ABOVE
        dst.push_back('i');
        utf8_append(dst, 0x0307);
    } else if (cp == 0x03A3) {
        // Final_Sigma depends on the source token on both sides, not the
        // (possibly expanded) lowercase output or the surrounding document.
        auto cased_neighbour = [&](size_t at, bool previous) {
            while (previous ? at > 0 : at < len) {
                const auto c = previous ? utf8_prev(text, at) : utf8_next(text, len, at);
                // Old exports only carry upper/lower tables.
                if (cased_ranges.empty()) return is_lower(c) || is_upper(c);
                if (!in_ranges(case_ignorable_ranges, c)) return in_ranges(cased_ranges, c);
            }
            return false;
        };
        const bool final_sigma = cased_neighbour(start, true) && !cased_neighbour(end, false);
        utf8_append(dst, final_sigma ? 0x03C2 : 0x03C3);
    } else {
        utf8_append(dst, to_lower_cp(cp));
    }
}

std::string TokenizerData::lowercase(std::string_view text) const {
    std::string result;
    result.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t start = i;
        uint32_t cp = utf8_next(text.data(), text.size(), i);
        append_lower(result, text.data(), text.size(), start, i, cp);
    }
    return result;
}

uint64_t TokenizerData::spacy_hash(const char* s, size_t len) const noexcept {
    if (len == 0) return 0;
    auto it = symbols_by_str.find(std::string(s, len));
    if (it != symbols_by_str.end()) return it->second;
    return murmurhash64a(s, static_cast<int>(len), 1ULL);
}

void TokenizerData::compute_token_features(
    const char* s, size_t len, CachedLexToken& out, const ModelData* model
) const {
    out.byte_len = static_cast<uint32_t>(len);
    out.orth_h = spacy_hash(s, len);
    out.row_id = model ? model->lookup_row(out.orth_h) : -1;

    // Decode codepoints once to build lower, prefix, suffix, word_shape, is_space
    std::string lower_s;
    lower_s.reserve(len);
    std::string shape_s;
    shape_s.reserve(len);

    bool all_space = (len > 0);
    size_t n_cp = 0;
    size_t first_end = 0;
    // Track last 3 codepoint start byte offsets
    size_t ring_pos[3] = {0, 0, 0};
    uint32_t last_shape = 0xFFFFFFFFu;
    int seq = 0;

    size_t pos = 0;
    while (pos < len) {
        size_t cp_start = pos;
        uint32_t cp = utf8_next(s, len, pos);
        if (n_cp == 0) first_end = pos;
        ring_pos[n_cp % 3] = cp_start;
        ++n_cp;

        if (!is_space(cp)) all_space = false;
        append_lower(lower_s, s, len, cp_start, pos, cp);

        uint32_t sc = cp;
        if (is_alpha(cp)) sc = is_upper(cp) ? 'X' : 'x';
        else if (is_digit(cp)) sc = 'd';
        if (sc == last_shape) {
            ++seq;
        } else {
            seq = 0;
            last_shape = sc;
        }
        if (seq < 4) utf8_append(shape_s, sc);
    }

    out.is_space = all_space ? 1 : 0;
    out.lower_h = spacy_hash(lower_s.data(), lower_s.size());

    // PREFIX: first 1 codepoint
    out.prefix_h = (n_cp > 0) ? spacy_hash(s, first_end) : 0;
    // SUFFIX: last 3 codepoints (or whole string if <= 3)
    size_t suf_start = (n_cp <= 3) ? 0 : ring_pos[n_cp % 3];
    out.suffix_h = (n_cp > 0) ? spacy_hash(s + suf_start, len - suf_start) : 0;
    // SHAPE: "LONG" if >= 100 codepoints (mirrors spacy.lang.lex_attrs.word_shape)
    if (n_cp >= 100) {
        out.shape_h = spacy_hash("LONG", 4);
    } else {
        out.shape_h = spacy_hash(shape_s.data(), shape_s.size());
    }

    // NORM: BASE_NORMS[orth] if present, else lower
    auto bit = base_norms.find(std::string(s, len));
    if (bit != base_norms.end()) {
        out.norm_h = spacy_hash(bit->second.data(), bit->second.size());
    } else {
        out.norm_h = out.lower_h;
    }
}

TokenizerScratch::~TokenizerScratch() {
    if (pcre2_tls) {
        free_pcre2_tls(pcre2_tls);
        pcre2_tls = nullptr;
    }
}

// ============================================================================
// Shared tokenizer algorithm (mirrors spacy/tokenizer.pyx)
// ============================================================================
static inline void emit_token(
    const CachedLexToken& c, uint32_t byte_start, std::vector<TokenizedToken>& out
) {
    TokenizedToken t;
    t.byte_start = byte_start;
    t.byte_end   = byte_start + c.byte_len;
    t.orth_h   = c.orth_h;
    t.norm_h   = c.norm_h;
    t.prefix_h = c.prefix_h;
    t.suffix_h = c.suffix_h;
    t.shape_h  = c.shape_h;
    t.lower_h  = c.lower_h;
    t.spacy    = 0;
    t.is_space = c.is_space;
    t.row_id   = c.row_id;
    out.push_back(t);
}

static bool try_special_or_cache(
    const TokenizerData& tok,
    uint64_t key,
    uint32_t base_offset,
    bool use_cache,
    bool& has_special,
    TokenizerScratch& tls,
    std::vector<TokenizedToken>& out
) {
    auto eit = tok.exceptions.find(key);
    if (eit != tok.exceptions.end()) {
        uint32_t cur = base_offset;
        for (const auto& et : eit->second) {
            TokenizedToken t;
            t.byte_start = cur;
            t.byte_end   = cur + static_cast<uint32_t>(et.orth.size());
            t.orth_h   = et.orth_h;
            t.norm_h   = et.norm_h;
            t.prefix_h = et.prefix_h;
            t.suffix_h = et.suffix_h;
            t.shape_h  = et.shape_h;
            t.lower_h  = et.lower_h;
            t.spacy    = 0;
            t.is_space = et.is_space;
            t.row_id   = et.row_id;
            out.push_back(t);
            cur = t.byte_end;
        }
        has_special = true;
        return true;
    }
    if (use_cache) {
        auto cit = tls.span_cache.find(key);
        if (cit != tls.span_cache.end()) {
            uint32_t cur = base_offset;
            for (const auto& ct : cit->second) {
                emit_token(ct, cur, out);
                cur += ct.byte_len;
            }
            return true;
        }
    }
    return false;
}

static void tokenize_span_native(
    const ModelData& model,
    const Pcre2RegexSet* pcre2_rx,
    int32_t tok_mode,
    bool use_cache,
    const char* text,
    uint32_t span_start,
    uint32_t span_len,
    TokenizerScratch& tls,
    std::vector<TokenizedToken>& out
) {
    const TokenizerData& tok = model.tok;
    const char* span = text + span_start;
    uint64_t orig_key = tok.spacy_hash(span, span_len);
    bool has_special = false;
    if (try_special_or_cache(tok, orig_key, span_start, use_cache, has_special, tls, out)) {
        return;
    }

    const size_t orig_out_size = out.size();
    auto find_pre = [&](const char* s, size_t n) -> size_t {
        return (tok_mode == 0 && pcre2_rx) ? pcre2_find_prefix(pcre2_rx, tls, s, n)
                                           : fast_find_prefix(tok, s, n);
    };
    auto find_suf = [&](const char* s, size_t n) -> size_t {
        return (tok_mode == 0 && pcre2_rx) ? pcre2_find_suffix(pcre2_rx, tls, s, n)
                                           : fast_find_suffix(tok, s, n);
    };
    auto find_inf = [&](const char* s, size_t n, std::vector<TokenizeSpan>& res) {
        if (tok_mode == 0 && pcre2_rx) pcre2_find_infixes(pcre2_rx, tls, s, n, res);
        else fast_find_infixes(tok, s, n, res);
    };

    // _split_affixes
    auto& prefixes = tls.prefix_buf;
    auto& suffixes = tls.suffix_buf;
    prefixes.clear();
    suffixes.clear();
    // Store suffixes reversed relative to end offsets; emit backwards later
    std::vector<std::pair<uint32_t, uint32_t>> pre_spans;
    std::vector<std::pair<uint32_t, uint32_t>> suf_spans;

    uint32_t cur_s = 0;
    uint32_t cur_len = span_len;
    uint32_t last_len = 0;
    while (cur_len > 0 && cur_len != last_len) {
        uint64_t k = tok.spacy_hash(span + cur_s, cur_len);
        if (tok.exceptions.find(k) != tok.exceptions.end()) break;
        last_len = cur_len;

        size_t pre_len = find_pre(span + cur_s, cur_len);
        if (pre_len != 0) {
            uint32_t m_s = cur_s + static_cast<uint32_t>(pre_len);
            uint32_t m_l = cur_len - static_cast<uint32_t>(pre_len);
            if (m_l > 0 && tok.exceptions.find(tok.spacy_hash(span + m_s, m_l)) != tok.exceptions.end()) {
                pre_spans.emplace_back(cur_s, static_cast<uint32_t>(pre_len));
                cur_s = m_s;
                cur_len = m_l;
                break;
            }
        }
        size_t suf_len = find_suf(span + cur_s + pre_len, cur_len - pre_len);
        if (suf_len != 0) {
            uint32_t ms_l = cur_len - static_cast<uint32_t>(suf_len);
            if (ms_l > 0 && tok.exceptions.find(tok.spacy_hash(span + cur_s, ms_l)) != tok.exceptions.end()) {
                suf_spans.emplace_back(cur_s + ms_l, static_cast<uint32_t>(suf_len));
                cur_len = ms_l;
                break;
            }
        }
        if (pre_len && suf_len && pre_len + suf_len <= cur_len) {
            pre_spans.emplace_back(cur_s, static_cast<uint32_t>(pre_len));
            suf_spans.emplace_back(cur_s + cur_len - static_cast<uint32_t>(suf_len), static_cast<uint32_t>(suf_len));
            cur_s += static_cast<uint32_t>(pre_len);
            cur_len -= static_cast<uint32_t>(pre_len + suf_len);
        } else if (pre_len) {
            pre_spans.emplace_back(cur_s, static_cast<uint32_t>(pre_len));
            cur_s += static_cast<uint32_t>(pre_len);
            cur_len -= static_cast<uint32_t>(pre_len);
        } else if (suf_len) {
            suf_spans.emplace_back(cur_s + cur_len - static_cast<uint32_t>(suf_len), static_cast<uint32_t>(suf_len));
            cur_len -= static_cast<uint32_t>(suf_len);
        }
    }

    auto emit_plain = [&](uint32_t off, uint32_t l) {
        CachedLexToken ct;
        tok.compute_token_features(span + off, l, ct, &model);
        emit_token(ct, span_start + off, out);
    };

    // _attach_tokens
    for (const auto& ps : pre_spans) emit_plain(ps.first, ps.second);

    if (cur_len > 0) {
        uint64_t mid_key = tok.spacy_hash(span + cur_s, cur_len);
        if (!try_special_or_cache(tok, mid_key, span_start + cur_s, use_cache, has_special, tls, out)) {
            auto& inf = tls.infix_buf;
            inf.clear();
            find_inf(span + cur_s, cur_len, inf);
            if (inf.empty()) {
                emit_plain(cur_s, cur_len);
            } else {
                uint32_t st = 0;
                for (const auto& m : inf) {
                    if (m.start == 0) continue; // spaCy skips matches starting at 0
                    if (m.start < st) continue;
                    if (m.start != st) emit_plain(cur_s + st, m.start - st);
                    if (m.start != m.end) emit_plain(cur_s + m.start, m.end - m.start);
                    st = m.end;
                }
                if (st < cur_len) emit_plain(cur_s + st, cur_len - st);
            }
        }
    }

    for (auto it = suf_spans.rbegin(); it != suf_spans.rend(); ++it) {
        emit_plain(it->first, it->second);
    }

    // Merge adjacent split tokens when their concatenation matches a special exception
    // (mirrors spaCy Tokenizer._apply_special_cases for e.g. p.S1808N -> p. + S1808N)
    if (out.size() > orig_out_size + 1) {
        size_t w = orig_out_size;
        size_t r = orig_out_size;
        while (r < out.size()) {
            bool merged = false;
            if (r + 1 < out.size() && out[r].byte_end == out[r + 1].byte_start) {
                uint32_t ms = out[r].byte_start;
                uint32_t me = out[r + 1].byte_end;
                uint64_t mk = tok.spacy_hash(text + ms, me - ms);
                auto eit = tok.exceptions.find(mk);
                if (eit != tok.exceptions.end() && eit->second.size() == 1) {
                    const auto& et = eit->second[0];
                    TokenizedToken t;
                    t.byte_start = ms; t.byte_end = me;
                    t.orth_h = et.orth_h; t.norm_h = et.norm_h;
                    t.prefix_h = et.prefix_h; t.suffix_h = et.suffix_h;
                    t.shape_h = et.shape_h; t.lower_h = et.lower_h;
                    t.spacy = out[r + 1].spacy; t.is_space = et.is_space; t.row_id = et.row_id;
                    out[w++] = t;
                    r += 2;
                    has_special = true;
                    merged = true;
                }
            }
            if (!merged) out[w++] = out[r++];
        }
        out.resize(w);
    }

    // Save to per-thread span cache when no special exception was involved
    if (use_cache && !has_special && out.size() > orig_out_size && tls.span_cache.size() < 65536) {
        std::vector<CachedLexToken> cached;
        cached.reserve(out.size() - orig_out_size);
        for (size_t i = orig_out_size; i < out.size(); ++i) {
            const auto& t = out[i];
            CachedLexToken ct;
            ct.orth_h = t.orth_h; ct.norm_h = t.norm_h;
            ct.prefix_h = t.prefix_h; ct.suffix_h = t.suffix_h;
            ct.shape_h = t.shape_h; ct.lower_h = t.lower_h;
            ct.is_space = t.is_space; ct.row_id = t.row_id;
            ct.byte_len = t.byte_end - t.byte_start;
            cached.push_back(ct);
        }
        tls.span_cache.emplace(orig_key, std::move(cached));
    }
}

void tokenize_doc_native(
    const ModelData& model,
    const Pcre2RegexSet* pcre2_rx,
    int32_t tok_mode,
    bool use_cache,
    const char* text,
    size_t text_len,
    TokenizerScratch& tls,
    std::vector<TokenizedToken>& out_tokens
) {
    out_tokens.clear();
    if (!text || text_len == 0) return;

    const TokenizerData& tok = model.tok;
    // Match spaCy tokenizer.pyx: leading whitespace stays inside the first token (never skipped).
    size_t pos = 0;
    size_t first_end = 0;
    uint32_t first_cp = utf8_next(text, text_len, first_end);
    bool in_ws = tok.is_space(first_cp);
    size_t start = 0;
    pos = first_end;
    while (pos < text_len) {
        size_t cp_pos = pos;
        uint32_t cp = utf8_next(text, text_len, pos);
        bool sp = tok.is_space(cp);
        if (sp != in_ws) {
            if (start < cp_pos) {
                tokenize_span_native(model, pcre2_rx, tok_mode, use_cache,
                                     text, static_cast<uint32_t>(start),
                                     static_cast<uint32_t>(cp_pos - start), tls, out_tokens);
            }
            if (cp == ' ') {
                if (!out_tokens.empty()) out_tokens.back().spacy = 1;
                start = pos; // skip single ASCII space delimiter
            } else {
                start = cp_pos;
            }
            in_ws = !in_ws;
        }
    }
    if (start < text_len) {
        tokenize_span_native(model, pcre2_rx, tok_mode, use_cache,
                             text, static_cast<uint32_t>(start),
                             static_cast<uint32_t>(text_len - start), tls, out_tokens);
        if (!out_tokens.empty()) {
            out_tokens.back().spacy = (text[text_len - 1] == ' ' && !in_ws) ? 1 : 0;
        }
    }
}

} // namespace scilg
