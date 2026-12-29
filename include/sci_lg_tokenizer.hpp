#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace scilg {

struct CodepointRange {
    uint32_t lo;
    uint32_t hi;
};

struct ExceptionToken {
    std::string orth;
    std::string norm; // empty if not explicitly overridden
    // Precomputed feature pack for zero-overhead emission
    uint64_t orth_h = 0;
    uint64_t norm_h = 0;
    uint64_t prefix_h = 0;
    uint64_t suffix_h = 0;
    uint64_t shape_h = 0;
    uint64_t lower_h = 0;
    uint8_t  is_space = 0;
    int32_t  row_id = -1;
};

struct TokenizedToken {
    uint32_t byte_start = 0;
    uint32_t byte_end   = 0;
    uint64_t orth_h   = 0;
    uint64_t norm_h   = 0;
    uint64_t prefix_h = 0;
    uint64_t suffix_h = 0;
    uint64_t shape_h  = 0;
    uint64_t lower_h  = 0;
    uint8_t  spacy    = 0;
    uint8_t  is_space = 0;
    int32_t  row_id   = -1;
};

struct CachedLexToken {
    uint64_t orth_h   = 0;
    uint64_t norm_h   = 0;
    uint64_t prefix_h = 0;
    uint64_t suffix_h = 0;
    uint64_t shape_h  = 0;
    uint64_t lower_h  = 0;
    uint8_t  is_space = 0;
    int32_t  row_id   = -1;
    uint32_t byte_len = 0;
};

struct TokenizeSpan {
    uint32_t start;
    uint32_t end;
};

// Shared immutable tokenizer & Unicode data parsed from sci_lg_native.bin
struct TokenizerData {
    bool loaded = false;

    std::string prefix_pcre2;
    std::string suffix_pcre2;
    std::string infix_pcre2;

    std::unordered_map<std::string, uint64_t> symbols_by_str;
    std::unordered_map<std::string, std::string> base_norms;
    std::unordered_map<uint64_t, std::vector<ExceptionToken>> exceptions;

    // Char classes & literals for Route B (zero-regex C++ FSM)
    std::vector<std::string> currencies;
    std::vector<std::string> units;
    std::vector<CodepointRange> icon_ranges;
    std::vector<CodepointRange> cc_alpha_lower_ranges;
    std::vector<CodepointRange> cc_alpha_upper_ranges;
    std::vector<CodepointRange> cc_alpha_ranges;
    std::vector<uint32_t> quote_cps;

    // Python-compatible Unicode tables
    std::vector<CodepointRange> alpha_ranges;
    std::vector<CodepointRange> upper_ranges;
    std::vector<CodepointRange> lower_ranges;
    std::vector<CodepointRange> digit_ranges;
    std::vector<CodepointRange> space_ranges;
    std::vector<CodepointRange> cased_ranges;
    std::vector<CodepointRange> case_ignorable_ranges;
    std::unordered_map<uint32_t, uint32_t> upper_to_lower;

    // ASCII fast lookup flags (0..127)
    uint8_t ascii_flags[128] = {}; // bit0=alpha, bit1=upper, bit2=lower, bit3=digit, bit4=space, bit5=quote

    void build_ascii_lut();

    // Fast Unicode predicates
    bool is_alpha(uint32_t cp) const noexcept;
    bool is_upper(uint32_t cp) const noexcept;
    bool is_lower(uint32_t cp) const noexcept;
    bool is_digit(uint32_t cp) const noexcept;
    bool is_space(uint32_t cp) const noexcept;
    bool is_icon(uint32_t cp) const noexcept;
    bool is_quote(uint32_t cp) const noexcept;
    bool is_cc_alpha(uint32_t cp) const noexcept;
    bool is_cc_alpha_lower(uint32_t cp) const noexcept;
    bool is_cc_alpha_upper(uint32_t cp) const noexcept;
    uint32_t to_lower_cp(uint32_t cp) const noexcept;
    void append_lower(std::string& dst, const char* text, size_t len,
                      size_t start, size_t end, uint32_t cp) const;
    std::string lowercase(std::string_view text) const;

    // Exact spaCy hashing & lexical features
    uint64_t spacy_hash(const char* s, size_t len) const noexcept;
    void compute_token_features(const char* s, size_t len, CachedLexToken& out, const class ModelData* model) const;
};

// MurmurHash64A (matches murmurhash.mrmr.hash64 with seed=1)
uint64_t murmurhash64a(const void* key, int len, uint64_t seed) noexcept;

// UTF-8 decoding helper (returns codepoint and advances pos)
inline uint32_t utf8_next(const char* s, size_t len, size_t& pos) noexcept {
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < len) {
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2; return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < len) {
        uint32_t cp = ((c0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3; return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < len) {
        uint32_t cp = ((c0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4; return cp;
    }
    ++pos;
    return c0;
}

inline uint32_t utf8_prev(const char* s, size_t& pos) noexcept {
    size_t end = pos;
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 && (static_cast<uint8_t>(s[pos]) & 0xC0) == 0x80) --pos;
    size_t tmp = pos;
    return utf8_next(s, end, tmp);
}

inline void utf8_append(std::string& out, uint32_t cp) {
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

// Per-thread reusable scratch & span cache for lock-free parallel tokenization
struct TokenizerScratch {
    std::unordered_map<uint64_t, std::vector<CachedLexToken>> span_cache;
    std::vector<TokenizeSpan> infix_buf;
    std::vector<CachedLexToken> prefix_buf;
    std::vector<CachedLexToken> suffix_buf;
    // Opaque pointer for PCRE2 per-thread match_data + jit_stack
    void* pcre2_tls = nullptr;

    ~TokenizerScratch();
};

// Route A: PCRE2-JIT exact regex matcher
struct Pcre2RegexSet;
Pcre2RegexSet* create_pcre2_regex_set(const TokenizerData& data, std::string& err);
void destroy_pcre2_regex_set(Pcre2RegexSet* p);
void free_pcre2_tls(void* tls);

size_t pcre2_find_prefix(const Pcre2RegexSet* rx, TokenizerScratch& tls, const char* s, size_t len);
size_t pcre2_find_suffix(const Pcre2RegexSet* rx, TokenizerScratch& tls, const char* s, size_t len);
void   pcre2_find_infixes(const Pcre2RegexSet* rx, TokenizerScratch& tls, const char* s, size_t len,
                          std::vector<TokenizeSpan>& out);

// Route B: zero-regex pure C++20 scientific tokenizer FSM
size_t fast_find_prefix(const TokenizerData& data, const char* s, size_t len);
size_t fast_find_suffix(const TokenizerData& data, const char* s, size_t len);
void   fast_find_infixes(const TokenizerData& data, const char* s, size_t len,
                         std::vector<TokenizeSpan>& out);

// Unified document tokenizer (mode: 0 = PCRE2-JIT, 1 = FAST C++ FSM)
void tokenize_doc_native(
    const class ModelData& model,
    const Pcre2RegexSet*   pcre2_rx,
    int32_t                tok_mode,
    bool                   use_cache,
    const char*            text,
    size_t                 text_len,
    TokenizerScratch&      tls,
    std::vector<TokenizedToken>& out_tokens
);

} // namespace scilg
