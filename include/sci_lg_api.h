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
    SCI_LG_BACKEND_CUDA_FP32      = 5,  // NVIDIA tok2vec + tagger, CPU decoding
};

// Pipeline subsets
enum SciLgPipeline {
    SCI_LG_PIPE_FULL     = 0,  // tok2vec + tagger + attribute_ruler + lemmatizer + parser + ner
    SCI_LG_PIPE_NER_ONLY = 1,  // ner only (uses independent tok2vec)
    SCI_LG_PIPE_SYNTAX   = 2,  // tok2vec + tagger + attribute_ruler + lemmatizer + parser
    SCI_LG_PIPE_TAG_ONLY = 3,  // tag, POS, morph and lemma without parser or NER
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

// The original GPU backends (gpu_fp32 / gpu_fp16) are ROCm. Probe CUDA separately.
SCI_LG_API int32_t sci_lg_has_gpu(const SciLgEngine* engine);
SCI_LG_API int32_t sci_lg_has_cuda(const SciLgEngine* engine);

SCI_LG_API int32_t sci_lg_run_batch(
    SciLgEngine*            engine,
    int32_t                 backend,
    int32_t                 pipeline,
    const SciLgBatchInput*  in,
    SciLgBatchOutput*       out,
    SciLgTimings*           timings
);

// Resolve an attribute-ruler hash when present, otherwise run lexical rules.
// An unrecognized nonzero hash returns an empty string.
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

// Tokenizer backends (zero-Python native)
enum SciLgTokenizerMode {
    SCI_LG_TOK_PCRE2 = 0,  // Route A: PCRE2-JIT exact scispaCy regexes
    SCI_LG_TOK_FAST  = 1,  // Route B: Zero-regex pure C++20 scientific FSM
};

typedef struct SciLgTokenSpan {
    uint32_t byte_start;
    uint32_t byte_end;
    uint64_t orth_h;
    uint64_t norm_h;
    uint64_t prefix_h;
    uint64_t suffix_h;
    uint64_t shape_h;
    uint64_t lower_h;
    uint8_t  spacy;
    uint8_t  is_space;
    int32_t  row_id;
} SciLgTokenSpan;

typedef struct SciLgTextResult {
    int32_t        n_docs;
    int32_t        total_tokens;
    uint32_t*      doc_offsets;   // [n_docs + 1]
    uint32_t*      byte_starts;   // [total_tokens]
    uint32_t*      byte_ends;     // [total_tokens]
    uint64_t*      feats;         // [total_tokens * 6]: NORM,PREFIX,SUFFIX,SHAPE,SPACY,IS_SPACE
    uint64_t*      orths;         // [total_tokens]
    uint64_t*      lowers;        // [total_tokens]
    int32_t*       row_ids;       // [total_tokens]
    uint8_t*       is_space;      // [total_tokens]
    int32_t*       tag_ids;       // [total_tokens]
    int32_t*       pos_ids;       // [total_tokens]
    int32_t*       morph_ids;     // [total_tokens]
    int32_t*       heads;         // [total_tokens]
    int32_t*       dep_ids;       // [total_tokens]
    int8_t*        sent_starts;   // [total_tokens]
    uint8_t*       ent_iob;       // [total_tokens]
    uint64_t*      lemma_hashes;  // [total_tokens]
    double         tok_ms;
    double         infer_ms;
    SciLgTimings   infer_timings;
} SciLgTextResult;

SCI_LG_API int32_t sci_lg_has_tokenizer(const SciLgEngine* engine);

SCI_LG_API int32_t sci_lg_tokenize_batch(
    SciLgEngine*     engine,
    int32_t          tok_mode,
    int32_t          use_cache,
    int32_t          n_docs,
    const char* const* texts,
    const uint32_t*  text_lens,
    uint32_t*        out_doc_offsets, // [n_docs + 1]
    SciLgTokenSpan*  out_tokens,      // if nullptr, only computes counts/offsets if needed
    int32_t          token_cap,
    int32_t*         out_total_tokens
);

// End-to-end zero-Python pipeline: raw UTF-8 texts -> native tokenize -> CPU/GPU inference.
// Caller must free via sci_lg_free_text_result().
SCI_LG_API int32_t sci_lg_run_texts(
    SciLgEngine*       engine,
    int32_t            tok_mode,
    int32_t            use_cache,
    int32_t            backend,
    int32_t            pipeline,
    int32_t            n_docs,
    const char* const* texts,
    const uint32_t*    text_lens,
    SciLgTextResult*   out_res
);

SCI_LG_API void sci_lg_free_text_result(SciLgTextResult* res);

// Label lookup: kind 0=TAG, 1=POS, 2=MORPH, 3=DEP, 4=AR lemma hash lookup
SCI_LG_API const char* sci_lg_get_label(const SciLgEngine* engine, int32_t kind, uint64_t id_or_hash);

SCI_LG_API const char* sci_lg_last_error(const SciLgEngine* engine);

#ifdef __cplusplus
}
#endif
