#pragma once

#include <cstdint>
#include <string>

#include "sci_lg_kernels.hpp"
#include "sci_lg_model.hpp"

namespace scilg {

// Compiled AttributeRuler: O(L) tag-bucketed rule application
void run_attribute_ruler(
    const ModelData& model,
    int32_t          L,
    const uint64_t*  lowers,
    const uint8_t*   is_space,
    int32_t*         tag_ids,      // in/out
    int32_t*         pos_ids,      // out
    int32_t*         morph_ids,    // out
    uint64_t*        lemma_hashes, // out (0 if unset by AR)
    ScratchArena&    arena
);

// Exact ArcEager transition-based dependency parser + deprojectivize + set_children_from_heads
void run_parser_decode(
    const ModelData& model,
    int32_t          L,
    const float*     cache,       // ((L + 1) * 8 * 384)
    const uint8_t*   is_space,
    int32_t*         out_heads,   // [L] relative offset (head_i - i)
    int32_t*         out_deps,    // [L] dep_id
    int8_t*          out_sents,   // [L] 1 = sent_start, -1 = not sent_start, 0 = unset
    ScratchArena&    arena
);

// Exact BiluoPushDown NER transition decoder
void run_ner_decode(
    const ModelData& model,
    int32_t          L,
    const float*     cache,       // ((L + 1) * 3 * 384)
    const int8_t*    sent_starts, // [L] (nullptr if parser disabled)
    const uint8_t*   is_space,    // [L]
    uint8_t*         out_ent_iob, // [L] 2=O, 3=B, 1=I
    ScratchArena&    arena
);

// Rule-based English lemmatizer (mirrors EnglishLemmatizer.rule_lemmatize)
std::string lemmatize_en_token(
    const ModelData& model,
    const char*      text,
    int32_t          pos_id,
    int32_t          morph_id,
    uint64_t         ar_lemma_hash
);

} // namespace scilg
