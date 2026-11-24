#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

// MLA: ROPE + CONCAT (+ VIEW + SET_ROWS): dst row = [src0 of the concat | rope(x)]; set_rows may be nullptr
void ggml_cuda_op_rope_concat_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * concat, ggml_tensor * set_rows);

bool ggml_cuda_should_fuse_rope_concat(const ggml_tensor * rope, const ggml_tensor * concat, const ggml_tensor * view, const ggml_tensor * set_rows);
