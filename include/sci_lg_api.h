#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef SCI_LG_BUILD_DLL
    #define SCI_LG_API __declspec(dllexport)
  #else
    #define SCI_LG_API __declspec(dllimport)
  #endif
#else
  #define SCI_LG_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Backend execution modes
enum SciLgBackend {
    SCI_LG_BACKEND_CPU_FP32       = 0,
    SCI_LG_BACKEND_CPU_INT8_ALL   = 1,
    SCI_LG_BACKEND_CPU_INT8_MIXED = 2,
    SCI_LG_BACKEND_GPU_FP32       = 3,
    SCI_LG_BACKEND_GPU_FP16       = 4,
};

// Pipeline subsets
enum SciLgPipeline {
    SCI_LG_PIPE_FULL     = 0,  // tok2vec + tagger + attribute_ruler + lemmatizer + parser + ner
    SCI_LG_PIPE_NER_ONLY = 1,  // ner only (uses independent tok2vec)
    SCI_LG_PIPE_SYNTAX   = 2,  // tok2vec + tagger + attribute_ruler + lemmatizer + parser
};

// Batch input view (zero-copy from caller)
typedef struct SciLgBatchInput {
    int32_t         n_docs;
    int32_t         total_tokens;
    const uint32_t* doc_offsets;   // length n_docs + 1
    const uint64_t* feats;         // [total_tokens * 6]: NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE
    const uint64_t* orths;         // [total_tokens]
    const uint64_t* lowers;        // [total_tokens]
    const int32_t*  row_ids;       // [total_tokens], optional (nullptr -> lookup via compact hash index)
    const uint8_t*  is_space;      // [total_tokens], optional (nullptr -> taken from feats[i*6+5])
} SciLgBatchInput;

// Batch output buffers (caller-allocated)
typedef struct SciLgBatchOutput {
    int32_t*  tag_ids;       // [total_tokens], optional
    int32_t*  pos_ids;       // [total_tokens], optional
    int32_t*  morph_ids;     // [total_tokens], optional
    int32_t*  heads;         // [total_tokens], relative head offset (same as token.head.i - token.i), optional
    int32_t*  dep_ids;       // [total_tokens], optional
    int8_t*   sent_starts;   // [total_tokens], 1 / -1 / 0, optional
    uint8_t*  ent_iob;       // [total_tokens], 2=O, 3=B, 1=I, optional
    uint64_t* lemma_hashes;  // [total_tokens], optional (0 if lemmatizer needs string fallback)
    float*    tokvecs;       // [total_tokens * 96], optional (matches doc.tensor)
} SciLgBatchOutput;

typedef struct SciLgTimings {
    double total_ms;
    double dense_ms;
    double transition_ms;
    double h2d_d2h_ms;
} SciLgTimings;

typedef struct SciLgEngine SciLgEngine;

SCI_LG_API SciLgEngine* sci_lg_create(
    const char* model_bin_path,
    const char* vectors_path,
    const char* idx_path,
    int32_t     n_threads,
    int32_t     enable_gpu
);

SCI_LG_API void sci_lg_destroy(SciLgEngine* engine);

SCI_LG_API int32_t sci_lg_has_gpu(const SciLgEngine* engine);

SCI_LG_API int32_t sci_lg_run_batch(
    SciLgEngine*            engine,
    int32_t                 backend,
    int32_t                 pipeline,
    const SciLgBatchInput*  in,
    SciLgBatchOutput*       out,
    SciLgTimings*           timings
);

// Fast lemma string lookup for tokens where rule-based lemma is produced natively
// Returns required byte length (excluding null terminator); writes truncated string if cap > 0.
SCI_LG_API int32_t sci_lg_lemmatize_token(
    SciLgEngine* engine,
    const char*  text,
    int32_t      pos_id,
    int32_t      morph_id,
    uint64_t     ar_lemma_hash,
    char*        out_buf,
    int32_t      out_cap
);

SCI_LG_API const char* sci_lg_last_error(const SciLgEngine* engine);

#ifdef __cplusplus
}
#endif
