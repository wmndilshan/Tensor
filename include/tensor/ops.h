#ifndef TENSOR_OPS_H
#define TENSOR_OPS_H

#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

tensor_status_t tensor_add(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t tensor_sub(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t tensor_mul(const tensor_t *a, const tensor_t *b, tensor_t *out);
tensor_status_t tensor_div(const tensor_t *a, const tensor_t *b, tensor_t *out);

tensor_status_t tensor_scalar_add(const tensor_t *a, float scalar, tensor_t *out);
tensor_status_t tensor_scalar_mul(const tensor_t *a, float scalar, tensor_t *out);

tensor_status_t tensor_sum(const tensor_t *a, tensor_t *out_scalar);
tensor_status_t tensor_mean(const tensor_t *a, tensor_t *out_scalar);

tensor_status_t tensor_transpose2d(const tensor_t *a, tensor_t *out);
tensor_status_t tensor_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out);

#ifdef __cplusplus
}
#endif

#endif
