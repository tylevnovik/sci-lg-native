#include "sci_lg_tokenizer.hpp"

#include <cstring>

namespace scilg {

// ============================================================================
// Route B: Zero-regex hand-written C++20 scientific tokenizer FSM
// Mirrors all decoded scispaCy en_core_sci_lg 0.5.4 prefix/suffix/infix rules.
// ============================================================================

static inline bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

static inline bool is_prefix_simple_ascii(char c) noexcept {
    switch (c) {
        case '%': case '=': case '+': case ',': case ':': case ';':
        case '!': case '?': case ')': case ']': case '}': case '<':
        case '>': case '_': case '#': case '*': case '&': case '\'':
        case '"': case '`': case '$':
            return true;
        default:
            return false;
    }
}

static inline bool is_suffix_simple_ascii(char c) noexcept {
    switch (c) {
        case ',': case ':': case ';': case '!': case '?':
        case '(': case ')': case '[': case ']': case '{': case '}':
        case '<': case '>': case '_': case '#': case '*': case '&':
        case '\'': case '"': case '`':
            return true;
        default:
            return false;
    }
}

static inline bool is_prefix_simple_cp(uint32_t cp) noexcept {
    switch (cp) {
        case 0x00A7: // §
        case 0x2026: // …
        case 0x00BF: case 0x061F: case 0x00A1: // ¿ ؟ ¡
        case 0x3002: case 0xFF1F: case 0xFF01: case 0xFF0C: // 。？！，
        case 0x3001: case 0xFF1B: case 0xFF1A: case 0xFF5E: // 、；：～
        case 0x00B7: case 0x0964: case 0x060C: case 0x06D4: // ·।،۔
        case 0x061B: case 0x066A: // ؛٪
        case 0x201D: case 0x201C: case 0x2018: case 0x00B4: // ”“‘´
        case 0x2019: case 0x201A: case 0x201E: case 0x00BB: // ’‚„»
        case 0x00AB: case 0x300C: case 0x300D: case 0x300E: // «「」『
        case 0x300F: case 0xFF08: case 0xFF09: case 0x3014: // 』（）〔
        case 0x3015: case 0x3010: case 0x3011: case 0x300A: // 〕【】《
        case 0x300B: case 0x3008: case 0x3009: case 0x2329: // 》〈〉〈
        case 0x232A: case 0x27E6: case 0x27E7: // 〉⟦⟧
            return true;
        default:
            return false;
    }
}

static inline bool is_suffix_simple_cp(uint32_t cp) noexcept {
    return is_prefix_simple_cp(cp) && cp != 0x00A7;
}

// Check negative lookahead for scispaCy opening brackets: ^\((?![^\(\s]+\)\S+)
static inline bool bracket_prefix_ok(const char* s, size_t len, char open_c, char close_c) noexcept {
    size_t i = 1;
    if (i >= len) return true;
    // If immediately followed by open_c or whitespace, lookahead fails -> split is OK
    if (s[i] == open_c || s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') return true;
    while (i < len && s[i] != open_c && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
        if (s[i] == close_c) {
            // Followed by \S+?
            return (i + 1 >= len);
        }
        ++i;
    }
    return true;
}

static inline bool match_currency_prefix(const TokenizerData& data, const char* s, size_t len, size_t& mlen) {
    // Sorted longest first
    for (const auto& cur : data.currencies) {
        size_t n = cur.size();
        if (n <= len && std::memcmp(s, cur.data(), n) == 0) {
            mlen = n;
            return true;
        }
    }
    return false;
}

size_t fast_find_prefix(const TokenizerData& data, const char* s, size_t len) {
    if (len == 0) return 0;
    unsigned char c0 = static_cast<unsigned char>(s[0]);

    if (c0 < 128) {
        if (c0 == '(') return bracket_prefix_ok(s, len, '(', ')') ? 1 : 0;
        if (c0 == '[') return bracket_prefix_ok(s, len, '[', ']') ? 1 : 0;
        if (c0 == '{') return bracket_prefix_ok(s, len, '{', '}') ? 1 : 0;
        if (c0 == '.' && len >= 2 && s[1] == '.') {
            size_t i = 2;
            while (i < len && s[i] == '.') ++i;
            return i;
        }
        if ((c0 == 'U' || c0 == 'C' || c0 == 'A') && len >= 2) {
            if (c0 == 'U' && len >= 3 && s[1] == 'S' && s[2] == '$') return 3;
            if ((c0 == 'C' || c0 == 'A') && s[1] == '$') return 2;
        }
        if (is_prefix_simple_ascii(static_cast<char>(c0))) return 1;
        return 0;
    }

    size_t pos = 0;
    uint32_t cp = utf8_next(s, len, pos);
    if (is_prefix_simple_cp(cp)) return pos;
    size_t cur_len = 0;
    if (match_currency_prefix(data, s, len, cur_len)) return cur_len;
    if (data.is_icon(cp)) return pos;
    return 0;
}

static inline bool is_suffix_dot_prev_ok(const TokenizerData& data, uint32_t cp) noexcept {
    if (cp < 128) {
        if (cp >= '0' && cp <= '9') return true;
        if (cp >= 'a' && cp <= 'z') return true;
        if (cp == '%' || cp == '-' || cp == ')' || cp == ']' || cp == '+' ||
            cp == '\'' || cp == '"' || cp == '`' || cp == ',' ||
            cp == '?' || cp == ':' || cp == '|') return true;
        return false;
    }
    if (cp == 0x00B2) return true; // ²
    if (data.is_cc_alpha_lower(cp) || data.is_quote(cp)) return true;
    return false;
}

size_t fast_find_suffix(const TokenizerData& data, const char* s, size_t len) {
    if (len == 0) return 0;

    // 1. Check trailing '..+' (ellipsis dots)
    if (s[len - 1] == '.' && len >= 2 && s[len - 2] == '.') {
        size_t i = len;
        while (i > 0 && s[i - 1] == '.') --i;
        return len - i;
    }

    // 2. Check last codepoint
    size_t end_pos = len;
    uint32_t last_cp = utf8_prev(s, end_pos);
    size_t last_bytes = len - end_pos;

    if (last_cp < 128) {
        char lc = static_cast<char>(last_cp);
        if (is_suffix_simple_ascii(lc)) return 1;
        // 's / 'S / ’s / ’S
        if ((lc == 's' || lc == 'S') && end_pos > 0) {
            size_t p2 = end_pos;
            uint32_t prev_cp = utf8_prev(s, p2);
            if (prev_cp == '\'' || prev_cp == 0x2019) return len - p2;
        }
        // (?<=[0-9])\+$
        if (lc == '+' && end_pos > 0 && is_ascii_digit(s[end_pos - 1])) return 1;
        // Trailing '.' lookbehind rules
        if (lc == '.' && end_pos > 0) {
            size_t p1 = end_pos;
            uint32_t c1 = utf8_prev(s, p1);
            if (is_suffix_dot_prev_ok(data, c1)) return 1;
            if (p1 > 0) {
                size_t p2 = p1;
                uint32_t c2 = utf8_prev(s, p2);
                // (?<=°[FfCcKk])\.$
                if (c2 == 0x00B0 && (c1 == 'F' || c1 == 'f' || c1 == 'C' || c1 == 'c' || c1 == 'K' || c1 == 'k')) {
                    return 1;
                }
                // (?<=[ALPHA_UPPER|\d][ALPHA_UPPER])\.$
                if (data.is_cc_alpha_upper(c1) && (data.is_cc_alpha_upper(c2) || (c2 >= '0' && c2 <= '9'))) {
                    return 1;
                }
            }
        }
    } else {
        if (is_suffix_simple_cp(last_cp) || data.is_icon(last_cp)) return last_bytes;
    }

    // 3. (?<=[0-9])(?:CURRENCY|UNITS)$
    for (const auto& cur : data.currencies) {
        size_t n = cur.size();
        if (n < len && std::memcmp(s + len - n, cur.data(), n) == 0 && is_ascii_digit(s[len - n - 1])) {
            return n;
        }
    }
    for (const auto& u : data.units) {
        size_t n = u.size();
        if (n < len && std::memcmp(s + len - n, u.data(), n) == 0 && is_ascii_digit(s[len - n - 1])) {
            return n;
        }
    }

    return 0;
}

static inline bool is_hyphen_punct(char c) noexcept {
    return c == '?' || c == '"' || c == ';' || c == ':' || c == '=' || c == ',' || c == '.';
}

void fast_find_infixes(const TokenizerData& data, const char* s, size_t len,
                       std::vector<TokenizeSpan>& out) {
    out.clear();
    if (len == 0) return;

    size_t pos = 0;
    uint32_t prev_cp = 0;
    bool has_prev = false;

    while (pos < len) {
        size_t cur_start = pos;
        unsigned char b0 = static_cast<unsigned char>(s[pos]);

        // ASCII fast paths
        if (b0 < 128) {
            // 1. \.\.+
            if (b0 == '.' && pos + 1 < len && s[pos + 1] == '.') {
                size_t j = pos + 2;
                while (j < len && s[j] == '.') ++j;
                out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(j)});
                pos = j;
                prev_cp = '.'; has_prev = true;
                continue;
            }
            // 2. (?<=[0-9])[+\-\*^](?=[0-9-])
            if (has_prev && prev_cp >= '0' && prev_cp <= '9' &&
                (b0 == '+' || b0 == '-' || b0 == '*' || b0 == '^') &&
                pos + 1 < len && (is_ascii_digit(s[pos + 1]) || s[pos + 1] == '-')) {
                out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(cur_start + 1)});
                pos = cur_start + 1;
                prev_cp = b0; has_prev = true;
                continue;
            }
            // 3. (?<=[ALPHA_LOWER])\.(?=[ALPHA_UPPER])
            if (has_prev && b0 == '.' && data.is_cc_alpha_lower(prev_cp) && pos + 1 < len) {
                size_t np = pos + 1;
                uint32_t next_cp = utf8_next(s, len, np);
                if (data.is_cc_alpha_upper(next_cp)) {
                    out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(cur_start + 1)});
                    pos = cur_start + 1;
                    prev_cp = '.'; has_prev = true;
                    continue;
                }
            }
            // 4. (?<=[ALPHA]),(?=[ALPHA])
            if (has_prev && b0 == ',' && data.is_cc_alpha(prev_cp) && pos + 1 < len) {
                size_t np = pos + 1;
                uint32_t next_cp = utf8_next(s, len, np);
                if (data.is_cc_alpha(next_cp)) {
                    out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(cur_start + 1)});
                    pos = cur_start + 1;
                    prev_cp = ','; has_prev = true;
                    continue;
                }
            }
            // 5. (?<=[ALPHA|"])[:<>=](?=[ALPHA])
            if (has_prev && (b0 == ':' || b0 == '<' || b0 == '>' || b0 == '=') &&
                (prev_cp == '"' || data.is_cc_alpha(prev_cp)) && pos + 1 < len) {
                size_t np = pos + 1;
                uint32_t next_cp = utf8_next(s, len, np);
                if (data.is_cc_alpha(next_cp)) {
                    out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(cur_start + 1)});
                    pos = cur_start + 1;
                    prev_cp = b0; has_prev = true;
                    continue;
                }
            }
            // 6. (?<=[ALPHA])[?";:=,.]*(?:–|—|--|---|——|~)(?=[ALPHA])
            if (has_prev && data.is_cc_alpha(prev_cp) &&
                (is_hyphen_punct(static_cast<char>(b0)) || b0 == '-' || b0 == '~')) {
                size_t j = pos;
                while (j < len && is_hyphen_punct(s[j])) ++j;
                size_t h_end = j;
                uint32_t h_last = 0;
                if (j < len) {
                    if (s[j] == '~') { h_end = j + 1; h_last = '~'; }
                    else if (s[j] == '-' && j + 1 < len && s[j + 1] == '-') {
                        if (j + 2 < len && s[j + 2] == '-') h_end = j + 3;
                        else h_end = j + 2;
                        h_last = '-';
                    } else if (static_cast<unsigned char>(s[j]) >= 0x80) {
                        size_t tp = j;
                        uint32_t cp1 = utf8_next(s, len, tp);
                        if (cp1 == 0x2013) { h_end = tp; h_last = cp1; } // –
                        else if (cp1 == 0x2014) { // — or ——
                            h_end = tp; h_last = cp1;
                            if (tp < len) {
                                size_t tp2 = tp;
                                uint32_t cp2 = utf8_next(s, len, tp2);
                                if (cp2 == 0x2014) h_end = tp2;
                            }
                        }
                    }
                }
                if (h_last && h_end < len) {
                    size_t np = h_end;
                    uint32_t next_cp = utf8_next(s, len, np);
                    if (data.is_cc_alpha(next_cp)) {
                        out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(h_end)});
                        pos = h_end;
                        prev_cp = h_last; has_prev = true;
                        continue;
                    }
                }
            }
            ++pos;
            prev_cp = b0; has_prev = true;
            continue;
        }

        // Non-ASCII codepoint
        uint32_t cp = utf8_next(s, len, pos);
        // … | × | CONCAT_ICONS
        if (cp == 0x2026 || cp == 0x00D7 || data.is_icon(cp)) {
            out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(pos)});
            prev_cp = cp; has_prev = true;
            continue;
        }
        // (?<=[ALPHA])(?:–|—|——)(?=[ALPHA])
        if (has_prev && data.is_cc_alpha(prev_cp) && (cp == 0x2013 || cp == 0x2014)) {
            size_t h_end = pos;
            if (cp == 0x2014 && pos < len) {
                size_t tp2 = pos;
                if (utf8_next(s, len, tp2) == 0x2014) h_end = tp2;
            }
            if (h_end < len) {
                size_t np = h_end;
                uint32_t next_cp = utf8_next(s, len, np);
                if (data.is_cc_alpha(next_cp)) {
                    out.push_back({static_cast<uint32_t>(cur_start), static_cast<uint32_t>(h_end)});
                    pos = h_end;
                    prev_cp = cp; has_prev = true;
                    continue;
                }
            }
        }
        prev_cp = cp; has_prev = true;
    }
}

} // namespace scilg
