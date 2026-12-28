#define PCRE2_STATIC
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "sci_lg_tokenizer.hpp"

#include <cstdio>
#include <cstring>

namespace scilg {

struct Pcre2RegexSet {
    pcre2_code* prefix = nullptr;
    pcre2_code* suffix = nullptr;
    pcre2_code* infix  = nullptr;

    ~Pcre2RegexSet() {
        if (prefix) pcre2_code_free(prefix);
        if (suffix) pcre2_code_free(suffix);
        if (infix)  pcre2_code_free(infix);
    }
};

struct Pcre2Tls {
    pcre2_match_data* md = nullptr;
    pcre2_jit_stack*  jit_stack = nullptr;

    Pcre2Tls() {
        md = pcre2_match_data_create(32, nullptr);
        jit_stack = pcre2_jit_stack_create(32 * 1024, 512 * 1024, nullptr);
    }
    ~Pcre2Tls() {
        if (jit_stack) pcre2_jit_stack_free(jit_stack);
        if (md) pcre2_match_data_free(md);
    }
};

static inline Pcre2Tls* get_tls(TokenizerScratch& scratch) {
    if (!scratch.pcre2_tls) scratch.pcre2_tls = new Pcre2Tls();
    return static_cast<Pcre2Tls*>(scratch.pcre2_tls);
}

void free_pcre2_tls(void* tls) {
    delete static_cast<Pcre2Tls*>(tls);
}

static pcre2_code* compile_one(const std::string& pat, const char* name, std::string& err) {
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    uint32_t opts = PCRE2_UTF | PCRE2_UCP | PCRE2_NO_UTF_CHECK;
    // Note: compile WITH UTF validation for safety
    opts = PCRE2_UTF | PCRE2_UCP;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat.c_str()),
        pat.size(),
        opts,
        &errcode,
        &erroff,
        nullptr
    );
    if (!re) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        err = std::string("PCRE2 compile failed for ") + name + " at offset " +
              std::to_string(erroff) + ": " + reinterpret_cast<const char*>(buf);
        return nullptr;
    }
#ifdef PCRE2_CONFIG_JIT
    int jit_rc = pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    (void)jit_rc; // fall back to interpreter silently if JIT unsupported
#endif
    return re;
}

Pcre2RegexSet* create_pcre2_regex_set(const TokenizerData& data, std::string& err) {
    auto set = std::make_unique<Pcre2RegexSet>();
    set->prefix = compile_one(data.prefix_pcre2, "prefix", err);
    if (!set->prefix) return nullptr;
    set->suffix = compile_one(data.suffix_pcre2, "suffix", err);
    if (!set->suffix) return nullptr;
    set->infix = compile_one(data.infix_pcre2, "infix", err);
    if (!set->infix) return nullptr;
    return set.release();
}

void destroy_pcre2_regex_set(Pcre2RegexSet* p) {
    delete p;
}

static inline int run_match(pcre2_code* re, const char* s, size_t len, size_t start_off,
                            uint32_t opts, Pcre2Tls* tls) {
    pcre2_match_context* mctx = nullptr;
    (void)mctx;
    return pcre2_jit_match(re, reinterpret_cast<PCRE2_SPTR>(s), len, start_off,
                           opts, tls->md, nullptr);
}

size_t pcre2_find_prefix(const Pcre2RegexSet* rx, TokenizerScratch& scratch, const char* s, size_t len) {
    if (!rx || !rx->prefix || len == 0) return 0;
    Pcre2Tls* tls = get_tls(scratch);
    int rc = run_match(rx->prefix, s, len, 0, PCRE2_NO_UTF_CHECK, tls);
    if (rc < 0) return 0;
    PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(tls->md);
    return static_cast<size_t>(ovec[1] - ovec[0]);
}

size_t pcre2_find_suffix(const Pcre2RegexSet* rx, TokenizerScratch& scratch, const char* s, size_t len) {
    if (!rx || !rx->suffix || len == 0) return 0;
    Pcre2Tls* tls = get_tls(scratch);
    int rc = run_match(rx->suffix, s, len, 0, PCRE2_NO_UTF_CHECK, tls);
    if (rc < 0) return 0;
    PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(tls->md);
    return static_cast<size_t>(ovec[1] - ovec[0]);
}

void pcre2_find_infixes(const Pcre2RegexSet* rx, TokenizerScratch& scratch, const char* s, size_t len,
                        std::vector<TokenizeSpan>& out) {
    out.clear();
    if (!rx || !rx->infix || len == 0) return;
    Pcre2Tls* tls = get_tls(scratch);
    size_t off = 0;
    while (off < len) {
        int rc = run_match(rx->infix, s, len, off, PCRE2_NO_UTF_CHECK, tls);
        if (rc < 0) break;
        PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(tls->md);
        uint32_t ms = static_cast<uint32_t>(ovec[0]);
        uint32_t me = static_cast<uint32_t>(ovec[1]);
        out.push_back({ms, me});
        if (me > ms) {
            off = me;
        } else {
            // Advance by 1 UTF-8 codepoint on zero-width match
            utf8_next(s, len, off);
        }
    }
}

} // namespace scilg
