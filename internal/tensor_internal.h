#ifndef TENSOR_INTERNAL_H
#define TENSOR_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t tensor_dtype_size(tensor_dtype_t dtype);
int tensor_is_contiguous(const tensor_t *t);
void tensor_compute_contiguous_strides(int ndim, const int64_t *shape, int64_t *strides);
tensor_status_t tensor_validate_shape(int ndim, const int64_t *shape, int64_t *numel_out);

void *tensor_alloc_device(size_t bytes, tensor_device_t device);
void tensor_free_device(void *ptr, tensor_device_t device);
tensor_status_t tensor_memcpy_device(void *dst, tensor_device_t dst_device, const void *src,
                                     tensor_device_t src_device, size_t bytes);

tensor_status_t cpu_tensor_fill(tensor_t *t, float value);
tensor_status_t cpu_add(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cpu_sub(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cpu_mul(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cpu_div(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cpu_scalar_add(const tensor_t *a, float scalar, tensor_t *out);
tensor_status_t cpu_scalar_mul(const tensor_t *a, float scalar, tensor_t *out);
tensor_status_t cpu_sum(const tensor_t *a, tensor_t *out_scalar);
tensor_status_t cpu_mean(const tensor_t *a, tensor_t *out_scalar);
tensor_status_t cpu_transpose2d(const tensor_t *a, tensor_t *out);
tensor_status_t cpu_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out);

tensor_status_t cuda_tensor_fill(tensor_t *t, float value);
tensor_status_t cuda_add(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cuda_sub(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cuda_mul(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cuda_div(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t cuda_scalar_add(const tensor_t *a, float scalar, tensor_t *out);
tensor_status_t cuda_scalar_mul(const tensor_t *a, float scalar, tensor_t *out);
tensor_status_t cuda_sum(const tensor_t *a, tensor_t *out_scalar);
tensor_status_t cuda_mean(const tensor_t *a, tensor_t *out_scalar);
tensor_status_t cuda_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out);

tensor_status_t tensor_validate_binary(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t tensor_validate_unary(const tensor_t *a, tensor_t *out);
tensor_status_t tensor_validate_matmul2d(const tensor_t *a, const tensor_t *b, tensor_t *out);

#ifdef __cplusplus
}
#endif

#endif
