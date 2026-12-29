#pragma once

#include "sci_lg_api.h"
#include "sci_lg_gpu.h"

// Private DLL interface. CPU clients use sci_lg_run_batch / sci_lg_run_texts.
// The plugin only owns dense model evaluation. Decoding and lexical rules
// remain in sci_lg_cpu.dll so CPU and CUDA use the same implementation.
#ifdef SCI_LG_BUILD_CUDA_DLL
#define SCI_LG_CUDA_API __declspec(dllexport)
#else
#define SCI_LG_CUDA_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SciLgCudaCtx SciLgCudaCtx;

SCI_LG_CUDA_API SciLgCudaCtx* sci_lg_cuda_create(
    const SciLgGpuWeights* weights, char* error, int32_t capacity);
SCI_LG_CUDA_API void sci_lg_cuda_destroy(SciLgCudaCtx* ctx);
SCI_LG_CUDA_API int32_t sci_lg_cuda_encode(
    SciLgCudaCtx* ctx, int32_t ner, const SciLgBatchInput* input,
    float* vectors, int32_t* tags, SciLgTimings* timings,
    char* error, int32_t capacity);

#ifdef __cplusplus
}
#endif
