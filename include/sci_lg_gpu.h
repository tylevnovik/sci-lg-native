#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef SCI_LG_BUILD_GPU_DLL
    #define SCI_LG_GPU_API __declspec(dllexport)
  #else
    #define SCI_LG_GPU_API __declspec(dllimport)
  #endif
#else
  #define SCI_LG_GPU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SciLgGpuCtx SciLgGpuCtx;

typedef struct SciLgGpuWeights {
    // Main tok2vec
    const float* t2v_emb[6];
    int32_t      t2v_emb_rows[6];
    int32_t      t2v_emb_cols[6];
    uint32_t     t2v_emb_seeds[6];
    const float* t2v_static_w;         // (96, 200)
    const float* t2v_embed_maxout_w;   // (288, 672)
    const float* t2v_embed_maxout_b;   // (288)
    const float* t2v_embed_ln_g;       // (96)
    const float* t2v_embed_ln_b;       // (96)
    const float* t2v_cnn_w[4];         // (288, 288)
    const float* t2v_cnn_b[4];         // (288)
    const float* t2v_cnn_ln_g[4];      // (96)
    const float* t2v_cnn_ln_b[4];      // (96)

    // Tagger
    const float* tagger_w;             // (49, 96)
    const float* tagger_b;             // (49)

    // Parser head
    const float* parser_t2v_w;         // (128, 96)
    const float* parser_t2v_b;         // (128)
    const float* parser_pre_w;         // (3072, 128)

    // NER tok2vec
    const float* ner_t2v_emb[4];
    int32_t      ner_t2v_emb_rows[4];
    int32_t      ner_t2v_emb_cols[4];
    uint32_t     ner_t2v_emb_seeds[4];
    const float* ner_t2v_static_w;       // (96, 200)
    const float* ner_t2v_embed_maxout_w; // (288, 480)
    const float* ner_t2v_embed_maxout_b; // (288)
    const float* ner_t2v_embed_ln_g;     // (96)
    const float* ner_t2v_embed_ln_b;     // (96)
    const float* ner_t2v_cnn_w[4];       // (288, 288)
    const float* ner_t2v_cnn_b[4];       // (288)
    const float* ner_t2v_cnn_ln_g[4];    // (96)
    const float* ner_t2v_cnn_ln_b[4];    // (96)

    // NER head
    const float* ner_t2v_w;            // (128, 96)
    const float* ner_t2v_b;            // (128)
    const float* ner_pre_w;            // (1152, 128)
    const float* ner_pre_b;            // (384)
    const float* ner_pre_pad;          // (3, 384)
    const float* ner_up_w;             // (6, 128)
    const float* ner_up_b;             // (6)

    // Global static vectors (600000 x 200 FP32)
    const float* vectors;
    int32_t      vectors_rows;
    int32_t      vectors_cols;

    // Optional pre-projected INT8 static vectors (SCIVPI8: 600000 x 96 for main & ner)
    int32_t       vectors_proj_i8;
    const int8_t* vectors_main_q;
    const float*  vectors_main_s;
    const int8_t* vectors_ner_q;
    const float*  vectors_ner_s;
} SciLgGpuWeights;

typedef struct SciLgGpuOutputs {
    float*   tokvecs;       // [total_tokens * 96] (optional, for main tok2vec parity)
    int32_t* tag_ids;       // [total_tokens] (if run_main)
    float*   parser_cache;  // [total_tokens * 3072] (if run_parser)
    float*   ner_cache;     // [total_tokens * 1152] (if run_ner && !gpu_biluo)
    uint8_t* ent_iob;       // [total_tokens] (if run_ner && gpu_biluo)
    double   dense_ms;
    double   transfer_ms;
} SciLgGpuOutputs;

SCI_LG_GPU_API SciLgGpuCtx* sci_lg_gpu_create(const SciLgGpuWeights* w, char* err_buf, int32_t err_cap);
SCI_LG_GPU_API void         sci_lg_gpu_destroy(SciLgGpuCtx* ctx);
SCI_LG_GPU_API int32_t      sci_lg_gpu_run(
    SciLgGpuCtx*     ctx,
    int32_t          use_fp16,
    int32_t          run_main,
    int32_t          run_parser,
    int32_t          run_ner,
    int32_t          gpu_biluo_decode,
    int32_t          n_docs,
    int32_t          total_tokens,
    const uint32_t*  doc_offsets,
    const uint64_t*  feats,         // [total_tokens * 6]
    const int32_t*   row_ids,       // [total_tokens]
    const uint8_t*   is_space,      // [total_tokens]
    SciLgGpuOutputs* out,
    char*            err_buf,
    int32_t          err_cap
);

#ifdef __cplusplus
}
#endif
