#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "sci_lg_tokenizer.hpp"

namespace scilg {

struct MappedFile {
    void*    handle = nullptr;
    void*    mapping = nullptr;
    const uint8_t* data = nullptr;
    size_t   size = 0;

    bool open_readonly(const char* path, std::string& err);
    void close();
    ~MappedFile() { close(); }
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

struct PackedLinearFP32 {
    int32_t N = 0;
    int32_t K = 0;
    // Packed in column blocks of NR=32 (or NR=16 tail): [n_blk][K][nr]
    std::vector<float> W_packed;
    const float* W_raw = nullptr; // row-major (N, K), points into model file
    const float* b = nullptr;     // (N), nullable
};

struct PackedLinearINT8 {
    int32_t N = 0;
    int32_t K = 0;
    int32_t K_pad = 0;  // rounded up to multiple of 4
    // Packed in column blocks of NR=16: [n_blk][K_pad/4][16][4] (int8_t)
    std::vector<int8_t>  W_packed;
    std::vector<float>   scale_w;   // (N)
    std::vector<int32_t> w_col_sum; // (N) sum_k W_q[n, k]
    const float* b = nullptr;
};

struct HashEmbedTable {
    int32_t col = 0;
    uint32_t seed = 0;
    int32_t rows = 0;
    int32_t dim = 96;
    const float* E = nullptr; // (rows, 96)
};

struct Tok2VecWeights {
    int32_t n_tables = 0;
    HashEmbedTable tables[6];
    PackedLinearFP32 static_w_f32;
    PackedLinearINT8 static_w_i8;
    const int8_t* static_proj_q = nullptr; // (vectors_rows, 96) if pre-projected INT8
    const float*  static_proj_s = nullptr; // (vectors_rows)
    PackedLinearFP32 embed_maxout_f32; // (288, n_in)
    PackedLinearINT8 embed_maxout_i8;
    const float* embed_ln_g = nullptr;
    const float* embed_ln_b = nullptr;

    PackedLinearFP32 cnn_f32[4]; // (288, 288)
    PackedLinearINT8 cnn_i8[4];
    const float* cnn_ln_g[4] = {};
    const float* cnn_ln_b[4] = {};
};

struct ParserMove {
    int32_t move_type = 0; // 0:S, 1:D, 2:L, 3:R, 4:B
    int32_t label_id = 0;
    int32_t is_decorated = 0;
    int32_t base_label_id = 0;
    int32_t head_label_id = 0;
};

struct NerMove {
    int32_t move_type = 0; // 0:M, 1:B, 2:I, 3:L, 4:U, 5:O
    uint64_t label_hash = 0;
};

struct ArRule1 {
    int32_t  rule_id;
    int32_t  tag_id;      // -1 = any
    uint64_t lower_hash;  // 0 = any
    int8_t   has_is_space;
    int8_t   is_space_val;
    int8_t   has_pos;
    int8_t   has_morph;
    int8_t   has_lemma;
    int8_t   has_tag;
    int32_t  out_pos_id;
    int32_t  out_morph_id;
    int32_t  out_lemma_sid;
    uint64_t out_lemma_hash;
    int32_t  out_tag_id;
};

struct ArRule2 {
    int32_t  rule_id;
    int32_t  target_idx;
    int32_t  t0_tag_id;
    uint64_t t0_lower_hash;
    int8_t   t0_has_is_space;
    int8_t   t0_is_space_val;
    int32_t  t1_tag_id;
    uint64_t t1_lower_hash;
    int8_t   t1_has_is_space;
    int8_t   t1_is_space_val;
    int8_t   has_pos;
    int8_t   has_morph;
    int8_t   has_lemma;
    int32_t  out_pos_id;
    int32_t  out_morph_id;
    int32_t  out_lemma_sid;
    uint64_t out_lemma_hash;
};

struct LemmaPosTable {
    std::string pos;
    std::vector<std::pair<std::string, std::string>> rules;
    std::unordered_map<std::string, std::string> exc;
    std::vector<std::string> index_words; // sorted for binary search
};

struct ModelData {
    MappedFile model_file;
    MappedFile vectors_file;
    MappedFile idx_file;

    // Vectors: raw (600,000 x 200 FP32) or pre-projected INT8 (SCIVPI8: 600,000 x 96 for main & ner)
    bool          vectors_proj_i8 = false;
    const float*  vectors = nullptr;
    const int8_t* vectors_main_q = nullptr;
    const float*  vectors_main_s = nullptr;
    const int8_t* vectors_ner_q = nullptr;
    const float*  vectors_ner_s = nullptr;
    int32_t vectors_rows = 0;
    int32_t vectors_cols = 0;
    size_t  vectors_data_offset = 128;

    // Compact hash index CSR: offsets[buckets+1], keys[n_keys], rows[n_keys]
    uint32_t idx_buckets = 1 << 20;
    uint32_t idx_keys_count = 0;
    const uint32_t* idx_offsets = nullptr;
    const uint64_t* idx_keys = nullptr;
    const uint32_t* idx_rows = nullptr;

    // Labels
    std::vector<std::string> tag_labels;
    std::vector<uint64_t>    tag_hashes;
    std::vector<std::string> pos_labels;
    std::vector<uint64_t>    pos_hashes;
    std::vector<std::string> morph_labels;
    std::vector<uint64_t>    morph_hashes;
    std::vector<std::string> dep_labels;
    std::vector<uint64_t>    dep_hashes;
    std::vector<std::string> lemma_strings;
    int32_t dep_root_id = 0;
    int32_t dep_subtok_id = 0;

    // AttributeRuler compiled tables
    std::vector<ArRule1> ar_rules_1_all;
    // Bucketed by tag_id (0..n_tags-1) plus wildcard bucket index n_tags
    std::vector<std::vector<ArRule1>> ar_by_tag;
    std::vector<ArRule2> ar_rules_2;
    const uint8_t* is_base_form = nullptr; // [n_pos * n_morph]

    // Lemmatizer tables
    std::vector<LemmaPosTable> lemma_tables;
    std::unordered_map<std::string, int32_t> lemma_pos_to_idx;

    // Neural weights
    Tok2VecWeights t2v_main;
    PackedLinearFP32 tagger_f32;
    PackedLinearINT8 tagger_i8;

    PackedLinearFP32 parser_t2v_f32; // (128, 96)
    PackedLinearINT8 parser_t2v_i8;
    PackedLinearFP32 parser_pre_f32; // (3072, 128)
    PackedLinearINT8 parser_pre_i8;
    const float* parser_pre_b = nullptr;   // (384)
    const float* parser_pre_pad = nullptr; // (8, 384)
    PackedLinearFP32 parser_up_f32;  // (90, 128)
    PackedLinearINT8 parser_up_i8;
    ParserMove parser_moves[90];

    Tok2VecWeights t2v_ner;
    PackedLinearFP32 ner_t2v_f32;    // (128, 96)
    PackedLinearINT8 ner_t2v_i8;
    PackedLinearFP32 ner_pre_f32;    // (1152, 128)
    PackedLinearINT8 ner_pre_i8;
    const float* ner_pre_b = nullptr;   // (384)
    const float* ner_pre_pad = nullptr; // (3, 384)
    PackedLinearFP32 ner_up_f32;     // (6, 128)
    PackedLinearINT8 ner_up_i8;
    NerMove ner_moves[6];

    // Native tokenizer rules, symbols, BASE_NORMS & Unicode tables
    TokenizerData tok;

    inline int32_t lookup_row(uint64_t orth) const noexcept {
        uint32_t b = static_cast<uint32_t>(orth) & (idx_buckets - 1);
        uint32_t lo = idx_offsets[b];
        uint32_t hi = idx_offsets[b + 1];
        for (uint32_t i = lo; i < hi; ++i) {
            if (idx_keys[i] == orth) {
                return static_cast<int32_t>(idx_rows[i]);
            }
        }
        return -1;
    }

    bool load(const char* model_bin_path, const char* vectors_path, const char* idx_path, std::string& err);
};

} // namespace scilg
