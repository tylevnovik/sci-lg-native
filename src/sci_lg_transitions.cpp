#include "sci_lg_transitions.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <vector>

namespace scilg {

// ============================================================================
// Compiled AttributeRuler (O(L) tag-bucketed exact rule engine)
// ============================================================================
void run_attribute_ruler(
    const ModelData& model,
    int32_t          L,
    const uint64_t*  lowers,
    const uint8_t*   is_space,
    int32_t*         tag_ids,
    int32_t*         pos_ids,
    int32_t*         morph_ids,
    uint64_t*        lemma_hashes,
    ScratchArena&    arena
) {
    if (L <= 0) return;
    size_t mark = arena.save();
    int32_t* pos_rid   = arena.alloc<int32_t>(L);
    int32_t* morph_rid = arena.alloc<int32_t>(L);
    int32_t* lemma_rid = arena.alloc<int32_t>(L);
    int32_t* tag_rid   = arena.alloc<int32_t>(L);
    for (int32_t i = 0; i < L; ++i) {
        pos_ids[i] = 0;
        morph_ids[i] = 0;
        lemma_hashes[i] = 0;
        pos_rid[i] = morph_rid[i] = lemma_rid[i] = tag_rid[i] = -1;
    }

    const int32_t n_tags = static_cast<int32_t>(model.tag_labels.size());
    const auto& wild_bucket = model.ar_by_tag[n_tags];

    auto apply_rule1 = [&](int32_t i, const ArRule1& r) {
        if (r.lower_hash && r.lower_hash != lowers[i]) return;
        if (r.has_is_space && r.is_space_val != static_cast<int8_t>(is_space[i] ? 1 : 0)) return;
        if (r.has_pos && r.rule_id >= pos_rid[i])       { pos_ids[i] = r.out_pos_id; pos_rid[i] = r.rule_id; }
        if (r.has_morph && r.rule_id >= morph_rid[i])   { morph_ids[i] = r.out_morph_id; morph_rid[i] = r.rule_id; }
        if (r.has_lemma && r.rule_id >= lemma_rid[i])   { lemma_hashes[i] = r.out_lemma_hash; lemma_rid[i] = r.rule_id; }
        if (r.has_tag && r.rule_id >= tag_rid[i])       { tag_ids[i] = r.out_tag_id; tag_rid[i] = r.rule_id; }
    };

    // Match against original predicted tags + wildcard bucket.
    // Note: in spaCy's AttributeRuler, all rules match against the Doc state BEFORE any rule writes
    // (because Matcher collects all matches first, sorts by rule_id, then applies!).
    int32_t* orig_tags = arena.alloc<int32_t>(L);
    std::memcpy(orig_tags, tag_ids, size_t(L) * sizeof(int32_t));

    for (int32_t i = 0; i < L; ++i) {
        int32_t tg = orig_tags[i];
        if (tg >= 0 && tg < n_tags) {
            for (const auto& r : model.ar_by_tag[tg]) apply_rule1(i, r);
        }
        for (const auto& r : wild_bucket) apply_rule1(i, r);
    }

    // 2-token rules (only 11 expanded rules)
    if (!model.ar_rules_2.empty() && L >= 2) {
        for (int32_t i = 0; i + 1 < L; ++i) {
            for (const auto& r : model.ar_rules_2) {
                if (r.t0_tag_id >= 0 && r.t0_tag_id != orig_tags[i]) continue;
                if (r.t0_lower_hash && r.t0_lower_hash != lowers[i]) continue;
                if (r.t0_has_is_space && r.t0_is_space_val != static_cast<int8_t>(is_space[i] ? 1 : 0)) continue;
                if (r.t1_tag_id >= 0 && r.t1_tag_id != orig_tags[i + 1]) continue;
                if (r.t1_lower_hash && r.t1_lower_hash != lowers[i + 1]) continue;
                if (r.t1_has_is_space && r.t1_is_space_val != static_cast<int8_t>(is_space[i + 1] ? 1 : 0)) continue;
                int32_t ti = i + r.target_idx;
                if (r.has_pos && r.rule_id >= pos_rid[ti])     { pos_ids[ti] = r.out_pos_id; pos_rid[ti] = r.rule_id; }
                if (r.has_morph && r.rule_id >= morph_rid[ti]) { morph_ids[ti] = r.out_morph_id; morph_rid[ti] = r.rule_id; }
                if (r.has_lemma && r.rule_id >= lemma_rid[ti]) { lemma_hashes[ti] = r.out_lemma_hash; lemma_rid[ti] = r.rule_id; }
            }
        }
    }
    arena.restore(mark);
}

// ============================================================================
// set_children_from_heads (exact mirror of spacy/tokens/doc.pyx)
// ============================================================================
static void set_children_from_heads_native(
    int32_t L,
    const int32_t* heads_rel,
    int32_t* l_edge,
    int32_t* r_edge,
    int8_t*  sent_starts,
    int8_t*  is_sent_start_mark
) {
    for (int32_t i = 0; i < L; ++i) {
        l_edge[i] = i;
        r_edge[i] = i;
    }
    bool done = false;
    int32_t loop_count = 0;
    while (!done) {
        for (int32_t i = 0; i < L; ++i) {
            int32_t h = i + heads_rel[i];
            if (h < 0 || h >= L) continue;
            if (l_edge[i] < l_edge[h]) l_edge[h] = l_edge[i];
            if (r_edge[i] > r_edge[h]) r_edge[h] = r_edge[i];
        }
        for (int32_t i = L - 1; i >= 0; --i) {
            int32_t h = i + heads_rel[i];
            if (h < 0 || h >= L) continue;
            if (r_edge[i] > r_edge[h]) r_edge[h] = r_edge[i];
            if (l_edge[i] < l_edge[h]) l_edge[h] = l_edge[i];
        }
        std::memset(is_sent_start_mark, 0, size_t(L));
        for (int32_t i = 0; i < L; ++i) {
            if (heads_rel[i] == 0) is_sent_start_mark[l_edge[i]] = 1;
        }
        done = true;
        int32_t cur_s = 0;
        for (int32_t i = 0; i < L; ++i) {
            if ((i > 0 && is_sent_start_mark[i]) || i == L - 1) {
                int32_t cur_e = i;
                for (int32_t j = cur_s; j < cur_e; ++j) {
                    int32_t h = j + heads_rel[j];
                    if (h < cur_s || h >= cur_e + 1) { done = false; break; }
                }
                if (!done) break;
                cur_s = i;
            }
        }
        if (++loop_count > 10) break;
    }
    for (int32_t i = 0; i < L; ++i) sent_starts[i] = -1;
    for (int32_t i = 0; i < L; ++i) {
        if (heads_rel[i] == 0) sent_starts[l_edge[i]] = 1;
    }
}

// ============================================================================
// Exact ArcEager Transition-Based Dependency Parser + deprojectivize
// ============================================================================
namespace {

struct ArcRec {
    int32_t head;
    int32_t child;
    int32_t label_id;
};

struct ParserState {
    int32_t L;
    int32_t b_i = 0;
    const uint8_t* is_space;
    std::vector<int32_t> stack;
    std::vector<int32_t> rebuffer;
    std::vector<int32_t> heads;        // absolute head, -1 if none
    std::vector<int32_t> labels;       // dep_id
    std::vector<uint8_t> unshiftable;
    std::vector<uint8_t> sent_starts;  // set during Break
    std::vector<std::vector<ArcRec>> left_arcs;
    std::vector<std::vector<ArcRec>> right_arcs;

    explicit ParserState(int32_t len, const uint8_t* sp)
        : L(len), is_space(sp),
          heads(len, -1), labels(len, 0),
          unshiftable(len, 0), sent_starts(len, 0),
          left_arcs(len), right_arcs(len) {
        stack.reserve(len);
        rebuffer.reserve(16);
    }

    int32_t stack_depth() const noexcept { return static_cast<int32_t>(stack.size()); }
    int32_t buf_len() const noexcept { return (L - b_i) + static_cast<int32_t>(rebuffer.size()); }
    bool is_final() const noexcept { return stack.empty() && buf_len() == 0; }

    int32_t S(int32_t i) const noexcept {
        if (i < 0 || i >= stack_depth()) return -1;
        return stack[stack.size() - static_cast<size_t>(i + 1)];
    }
    int32_t B(int32_t i) const noexcept {
        if (i < 0) return -1;
        int32_t rs = static_cast<int32_t>(rebuffer.size());
        if (i < rs) return rebuffer[rs - (i + 1)];
        int32_t bi = b_i + (i - rs);
        return (bi >= L) ? -1 : bi;
    }
    int32_t nth_child(const std::vector<std::vector<ArcRec>>& map, int32_t head, int32_t idx) const noexcept {
        if (head < 0 || head >= L || idx < 1) return -1;
        const auto& v = map[head];
        int32_t seen = 0;
        for (int32_t i = static_cast<int32_t>(v.size()) - 1; i >= 0; --i) {
            if (v[i].child != -1) {
                if (++seen == idx) return v[i].child;
            }
        }
        return -1;
    }
    int32_t Lc(int32_t h, int32_t idx) const noexcept { return nth_child(left_arcs, h, idx); }
    int32_t Rc(int32_t h, int32_t idx) const noexcept { return nth_child(right_arcs, h, idx); }

    bool is_sent_start(int32_t w) const noexcept { return (w >= 0 && w < L) ? (sent_starts[w] != 0) : false; }
    bool has_head(int32_t c) const noexcept { return (c >= 0 && c < L) ? (heads[c] >= 0) : false; }

    void set_context8(int32_t ids[8]) const noexcept {
        ids[0] = B(0);
        ids[1] = B(1);
        ids[2] = S(0);
        ids[3] = S(1);
        ids[4] = S(2);
        ids[5] = Lc(B(0), 1);
        ids[6] = Lc(S(0), 1);
        ids[7] = Rc(S(0), 1);
    }

    void push() {
        int32_t b0;
        if (!rebuffer.empty()) { b0 = rebuffer.back(); rebuffer.pop_back(); }
        else { b0 = b_i++; }
        stack.push_back(b0);
    }
    void pop() { stack.pop_back(); }
    void unshift() {
        int32_t s0 = stack.back();
        unshiftable[s0] = 1;
        rebuffer.push_back(s0);
        stack.pop_back();
    }
    void del_arc(int32_t h, int32_t c) {
        if (h < 0 || h >= L) return;
        auto& v = (h > c) ? left_arcs[h] : right_arcs[h];
        if (v.empty()) return;
        if (v.back().head == h && v.back().child == c) {
            v.pop_back();
        } else {
            for (size_t i = 0; i + 1 < v.size(); ++i) {
                if (v[i].head == h && v[i].child == c) {
                    v[i].head = -1; v[i].child = -1; v[i].label_id = 0;
                    break;
                }
            }
        }
    }
    void add_arc(int32_t h, int32_t c, int32_t lbl) {
        if (has_head(c)) del_arc(heads[c], c);
        ArcRec arc{h, c, lbl};
        if (h > c) left_arcs[h].push_back(arc);
        else right_arcs[h].push_back(arc);
        heads[c] = h;
        labels[c] = lbl;
    }
};

} // namespace

void run_parser_decode(
    const ModelData& model,
    int32_t          L,
    const float*     cache,
    const uint8_t*   is_space,
    int32_t*         out_heads,
    int32_t*         out_deps,
    int8_t*          out_sents,
    ScratchArena&    arena
) {
    if (L <= 0) return;
    ParserState st(L, is_space);
    alignas(64) float h128[128];
    alignas(64) float scores[90];
    int32_t ids[8];
    int32_t max_steps = L * 8 + 32;

    const float* up_w = model.parser_up_f32.W_raw;
    const float* up_b = model.parser_up_f32.b;
    const int32_t subtok_id = model.dep_subtok_id;

    int32_t steps = 0;
    while (!st.is_final() && steps++ < max_steps) {
        st.set_context8(ids);
        sum_features_maxout3_128(cache, ids, 8, model.parser_pre_b, h128);
        matvec_fp32_128(up_w, up_b, h128, scores, 90);

        int32_t s0 = st.S(0);
        int32_t b0 = st.B(0);
        int32_t sd = st.stack_depth();
        int32_t bl = st.buf_len();
        bool b0_ss = st.is_sent_start(b0);

        // Shift(0), Reduce(1), Left(2), Right(3), Break(4)
        bool v_type[5];
        v_type[0] = (sd == 0) || (bl >= 2 && !b0_ss && !(b0 >= 0 && st.unshiftable[b0]));
        v_type[1] = (sd > 0); // cannot_sent_start is always 0 before set_children_from_heads
        v_type[2] = (sd > 0 && bl > 0 && !b0_ss);
        v_type[3] = (sd > 0 && bl > 0 && !b0_ss);
        int32_t b1 = st.B(1);
        v_type[4] = (bl >= 2 && b1 == b0 + 1 && !st.is_sent_start(b1));

        int32_t best = -1;
        float best_score = -1e30f;
        for (int32_t m = 0; m < 90; ++m) {
            const auto& mv = model.parser_moves[m];
            bool ok = v_type[mv.move_type];
            if (ok && mv.label_id == subtok_id && (mv.move_type == 2 || mv.move_type == 3)) {
                ok = (s0 == b0 - 1);
            }
            if (ok && scores[m] > best_score) {
                best_score = scores[m];
                best = m;
            }
        }
        if (best < 0) break;
        const auto& act = model.parser_moves[best];
        switch (act.move_type) {
            case 0: st.push(); break;
            case 1:
                if (st.has_head(s0) || sd == 1) st.pop();
                else st.unshift();
                break;
            case 2:
                st.add_arc(b0, s0, act.label_id);
                if (b0 >= 0 && b0 < L) st.unshiftable[b0] = 0;
                st.pop();
                break;
            case 3:
                st.add_arc(s0, b0, act.label_id);
                st.push();
                break;
            case 4:
                if (b1 >= 0 && b1 < L) st.sent_starts[b1] = 1;
                break;
        }
    }

    // Populate initial heads/deps (unattached tokens default to self-root)
    for (int32_t i = 0; i < L; ++i) {
        if (st.heads[i] >= 0) {
            out_heads[i] = st.heads[i] - i;
            out_deps[i] = st.labels[i];
        } else {
            out_heads[i] = 0;
            out_deps[i] = model.dep_root_id;
        }
    }
    for (int32_t i = 0; i < L; ++i) {
        if (out_heads[i] == 0) out_deps[i] = model.dep_root_id;
    }

    // Check if any token has a decorated label ("X||Y") requiring deprojectivize
    bool has_deco = false;
    for (int32_t i = 0; i < L; ++i) {
        if (model.dep_labels[out_deps[i]].find("||") != std::string::npos) {
            has_deco = true;
            break;
        }
    }

    size_t mark = arena.save();
    int32_t* l_edge = arena.alloc<int32_t>(L);
    int32_t* r_edge = arena.alloc<int32_t>(L);
    int8_t*  ss_mark = arena.alloc<int8_t>(L);

    if (has_deco) {
        // Build children adjacency list in doc order (matches spaCy token.children)
        std::vector<std::vector<int32_t>> children(L);
        for (int32_t i = 0; i < L; ++i) {
            int32_t h = i + out_heads[i];
            if (h != i && h >= 0 && h < L) children[h].push_back(i);
        }
        std::vector<int32_t> q, next_q;
        for (int32_t i = 0; i < L; ++i) {
            const std::string& lbl = model.dep_labels[out_deps[i]];
            size_t pos = lbl.find("||");
            if (pos == std::string::npos) continue;
            std::string base_l = lbl.substr(0, pos);
            std::string head_l = lbl.substr(pos + 2);
            int32_t new_lbl_id = out_deps[i];
            int32_t head_lbl_id = -1;
            for (size_t d = 0; d < model.dep_labels.size(); ++d) {
                if (model.dep_labels[d] == base_l) new_lbl_id = static_cast<int32_t>(d);
                if (model.dep_labels[d] == head_l) head_lbl_id = static_cast<int32_t>(d);
            }
            int32_t cur_head = i + out_heads[i];
            int32_t new_head = cur_head;
            q.clear();
            q.push_back(cur_head);
            bool found = false;
            std::vector<uint8_t> visited(L, 0);
            visited[cur_head] = 1;
            while (!q.empty() && !found) {
                next_q.clear();
                for (int32_t qt : q) {
                    for (int32_t ch : children[qt]) {
                        if (is_space[ch] || ch == i) continue;
                        if (out_deps[ch] == head_lbl_id) {
                            new_head = ch;
                            found = true;
                            break;
                        }
                        if (!visited[ch]) {
                            visited[ch] = 1;
                            next_q.push_back(ch);
                        }
                    }
                    if (found) break;
                }
                q.swap(next_q);
            }
            out_heads[i] = new_head - i;
            out_deps[i] = new_lbl_id;
        }
    }

    set_children_from_heads_native(L, out_heads, l_edge, r_edge, out_sents, ss_mark);
    arena.restore(mark);
}

// ============================================================================
// Exact BiluoPushDown NER Decoder
// ============================================================================
void run_ner_decode(
    const ModelData& model,
    int32_t          L,
    const float*     cache,
    const int8_t*    sent_starts,
    const uint8_t*   is_space,
    uint8_t*         out_ent_iob,
    ScratchArena&    arena
) {
    (void)arena;
    if (L <= 0) return;
    std::memset(out_ent_iob, 2, size_t(L)); // default O=2

    int32_t b_i = 0;
    bool ent_open = false;
    int32_t ent_start = -1;
    uint64_t ent_label = 0;

    alignas(64) float h128[128];
    alignas(64) float scores[6];
    int32_t ids[3];

    const float* up_w = model.ner_up_f32.W_raw;
    const float* up_b = model.ner_up_f32.b;

    while (b_i < L) {
        ids[0] = b_i;
        if (ent_open) {
            ids[1] = ent_start;
            ids[2] = b_i - 1;
        } else {
            ids[1] = -1;
            ids[2] = -1;
        }
        sum_features_maxout3_128(cache, ids, 3, model.ner_pre_b, h128);
        matvec_fp32_128(up_w, up_b, h128, scores, 6);

        int32_t buf_len = L - b_i;
        bool b0_space = (is_space[b_i] != 0);
        bool b1_ss = (sent_starts && b_i + 1 < L && sent_starts[b_i + 1] == 1);

        int32_t best = -1;
        float best_score = -1e30f;
        for (int32_t m = 0; m < 6; ++m) {
            const auto& mv = model.ner_moves[m];
            bool ok = false;
            switch (mv.move_type) {
                case 0: ok = false; break; // M
                case 1: // B
                    ok = (!ent_open && buf_len >= 2 && mv.label_hash != 0 && !b1_ss && !b0_space);
                    break;
                case 2: // I
                    ok = (ent_open && buf_len >= 2 && mv.label_hash != 0 && ent_label == mv.label_hash && !b1_ss);
                    break;
                case 3: // L
                    ok = (ent_open && mv.label_hash != 0 && ent_label == mv.label_hash);
                    break;
                case 4: // U
                    ok = (!ent_open && mv.label_hash != 0 && !b0_space);
                    break;
                case 5: // O
                    ok = (!ent_open);
                    break;
            }
            if (ok && scores[m] > best_score) {
                best_score = scores[m];
                best = m;
            }
        }
        if (best < 0) break;
        const auto& act = model.ner_moves[best];
        switch (act.move_type) {
            case 1: // B
                ent_open = true; ent_start = b_i; ent_label = act.label_hash;
                break;
            case 2: // I
                break;
            case 3: // L
                out_ent_iob[ent_start] = 3; // B
                for (int32_t k = ent_start + 1; k <= b_i; ++k) out_ent_iob[k] = 1; // I
                ent_open = false; ent_start = -1; ent_label = 0;
                break;
            case 4: // U
                out_ent_iob[b_i] = 3; // B
                break;
            case 5: // O
                out_ent_iob[b_i] = 2;
                break;
        }
        ++b_i;
    }
}

// ============================================================================
// Rule-based English Lemmatizer (mirrors EnglishLemmatizer.rule_lemmatize)
// ============================================================================
static bool is_alpha(const TokenizerData& tok, const std::string& s) {
    if (s.empty()) return false;
    for (size_t i = 0; i < s.size();) {
        uint32_t cp = utf8_next(s.data(), s.size(), i);
        if (tok.loaded ? !tok.is_alpha(cp) : (cp >= 128 || !std::isalpha(static_cast<unsigned char>(cp))))
            return false;
    }
    return true;
}

std::string lemmatize_en_token(
    const ModelData& model,
    const char*      text,
    int32_t          pos_id,
    int32_t          morph_id,
    uint64_t         ar_lemma_hash
) {
    if (ar_lemma_hash != 0) {
        // Caller should handle AR lemma directly via hash/string if available
        return {};
    }
    std::string orig(text ? text : "");
    if (pos_id < 0 || size_t(pos_id) >= model.pos_labels.size()) return orig;
    std::string upos = model.tok.lowercase(model.pos_labels[pos_id]);
    std::string low = model.tok.lowercase(orig);
    if (upos.empty() || upos == "eol" || upos == "space") return low;

    int32_t n_morph = static_cast<int32_t>(model.morph_labels.size());
    if (model.is_base_form && morph_id >= 0 && morph_id < n_morph) {
        if (model.is_base_form[size_t(pos_id) * n_morph + morph_id]) return low;
    }

    auto it = model.lemma_pos_to_idx.find(upos);
    if (it == model.lemma_pos_to_idx.end()) {
        return (upos == "propn") ? orig : low;
    }
    const LemmaPosTable& tbl = model.lemma_tables[it->second];

    // The exporter resolves exception ordering against rules and the index.
    auto eit = tbl.exc.find(low);
    if (eit != tbl.exc.end()) return eit->second;

    std::string oov_first;
    for (const auto& rule : tbl.rules) {
        const std::string& old_s = rule.first;
        const std::string& new_s = rule.second;
        if (low.size() >= old_s.size() &&
            std::memcmp(low.data() + low.size() - old_s.size(), old_s.data(), old_s.size()) == 0) {
            std::string form = low.substr(0, low.size() - old_s.size()) + new_s;
            if (form.empty()) continue;
            if (!is_alpha(model.tok, form) ||
                std::binary_search(tbl.index_words.begin(), tbl.index_words.end(), form)) {
                return form;
            } else if (oov_first.empty()) {
                oov_first = std::move(form);
            }
        }
    }
    if (!oov_first.empty()) return oov_first;
    return orig;
}

} // namespace scilg
