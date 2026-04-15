#include "internal/tensor_internal.h"

#include <string.h>

static tensor_status_t validate_f32(const tensor_t *t) {
  if (!t || !t->data) {
    tensor_set_error("null tensor");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (t->dtype != TENSOR_DTYPE_F32) {
    tensor_set_error("only float32 is supported");
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }
  if (!tensor_is_contiguous(t)) {
    tensor_set_error("only contiguous tensors are supported");
    return TENSOR_STATUS_NOT_CONTIGUOUS;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_tensor_fill(tensor_t *t, float value) {
  tensor_status_t st = validate_f32(t);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  float *dst = (float *)t->data;
  for (int64_t i = 0; i < t->numel; ++i) {
    dst[i] = value;
  }
  return TENSOR_STATUS_OK;
}

static tensor_status_t cpu_binary_loop(const tensor_t *a, const tensor_t *b, tensor_t *out, int op) {
  float *pa = (float *)a->data;
  float *pb = (float *)b->data;
  float *po = (float *)out->data;
  for (int64_t i = 0; i < a->numel; ++i) {
    if (op == 0) po[i] = pa[i] + pb[i];
    if (op == 1) po[i] = pa[i] - pb[i];
    if (op == 2) po[i] = pa[i] * pb[i];
    if (op == 3) po[i] = pa[i] / pb[i];
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_add(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return cpu_binary_loop(a, b, out, 0);
}
tensor_status_t cpu_sub(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return cpu_binary_loop(a, b, out, 1);
}
tensor_status_t cpu_mul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return cpu_binary_loop(a, b, out, 2);
}
tensor_status_t cpu_div(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return cpu_binary_loop(a, b, out, 3);
}

tensor_status_t cpu_scalar_add(const tensor_t *a, float scalar, tensor_t *out) {
  float *pa = (float *)a->data;
  float *po = (float *)out->data;
  for (int64_t i = 0; i < a->numel; ++i) {
    po[i] = pa[i] + scalar;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_scalar_mul(const tensor_t *a, float scalar, tensor_t *out) {
  float *pa = (float *)a->data;
  float *po = (float *)out->data;
  for (int64_t i = 0; i < a->numel; ++i) {
    po[i] = pa[i] * scalar;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_sum(const tensor_t *a, tensor_t *out_scalar) {
  float acc = 0.0f;
  float *pa = (float *)a->data;
  for (int64_t i = 0; i < a->numel; ++i) {
    acc += pa[i];
  }
  ((float *)out_scalar->data)[0] = acc;
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_mean(const tensor_t *a, tensor_t *out_scalar) {
  tensor_status_t st = cpu_sum(a, out_scalar);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  ((float *)out_scalar->data)[0] /= (float)a->numel;
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_transpose2d(const tensor_t *a, tensor_t *out) {
  int64_t rows = a->shape[0];
  int64_t cols = a->shape[1];
  float *src = (float *)a->data;
  float *dst = (float *)out->data;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cpu_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  int64_t m = a->shape[0];
  int64_t k = a->shape[1];
  int64_t n = b->shape[1];
  float *pa = (float *)a->data;
  float *pb = (float *)b->data;
  float *po = (float *)out->data;
  memset(po, 0, out->bytes);
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t kk = 0; kk < k; ++kk) {
      float av = pa[i * k + kk];
      for (int64_t j = 0; j < n; ++j) {
        po[i * n + j] += av * pb[kk * n + j];
      }
    }
  }
  return TENSOR_STATUS_OK;
}
