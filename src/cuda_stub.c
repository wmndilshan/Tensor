#include "internal/tensor_internal.h"

static tensor_status_t no_cuda(const char *op) {
  tensor_set_error("%s unavailable: build with CUDA enabled", op);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t cuda_tensor_fill(tensor_t *t, float value) {
  (void)t;
  (void)value;
  return no_cuda("cuda_tensor_fill");
}
tensor_status_t cuda_add(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  (void)a;
  (void)b;
  (void)out;
  return no_cuda("cuda_add");
}
tensor_status_t cuda_sub(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  (void)a;
  (void)b;
  (void)out;
  return no_cuda("cuda_sub");
}
tensor_status_t cuda_mul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  (void)a;
  (void)b;
  (void)out;
  return no_cuda("cuda_mul");
}
tensor_status_t cuda_div(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  (void)a;
  (void)b;
  (void)out;
  return no_cuda("cuda_div");
}
tensor_status_t cuda_scalar_add(const tensor_t *a, float scalar, tensor_t *out) {
  (void)a;
  (void)scalar;
  (void)out;
  return no_cuda("cuda_scalar_add");
}
tensor_status_t cuda_scalar_mul(const tensor_t *a, float scalar, tensor_t *out) {
  (void)a;
  (void)scalar;
  (void)out;
  return no_cuda("cuda_scalar_mul");
}
tensor_status_t cuda_sum(const tensor_t *a, tensor_t *out_scalar) {
  (void)a;
  (void)out_scalar;
  return no_cuda("cuda_sum");
}
tensor_status_t cuda_mean(const tensor_t *a, tensor_t *out_scalar) {
  (void)a;
  (void)out_scalar;
  return no_cuda("cuda_mean");
}
tensor_status_t cuda_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  (void)a;
  (void)b;
  (void)out;
  return no_cuda("cuda_matmul");
}
