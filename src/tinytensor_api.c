#include "tinytensor.h"

#include <stdlib.h>
#include <string.h>

#include "internal/tensor_internal.h"
#include "tensor/ops.h"
#include "tensor/tensor.h"

struct tt_context {
  int reserved;
};

struct tt_tensor {
  tensor_t t;
};

static tt_status map_status(tensor_status_t st) { return (tt_status)st; }

static tt_status make_tensor_ptr(tensor_t *src, tt_tensor **out) {
  tt_tensor *h = (tt_tensor *)calloc(1, sizeof(tt_tensor));
  if (!h) {
    tensor_set_error("allocation failed for tensor handle");
    return TT_STATUS_ALLOC_FAILED;
  }
  h->t = *src;
  *out = h;
  return TT_STATUS_OK;
}

static void release_handle_on_error(tt_tensor *h) {
  if (h) {
    tensor_destroy(&h->t);
    free(h);
  }
}

tt_status tt_context_create(tt_context **out_ctx) {
  if (!out_ctx) return TT_STATUS_INVALID_ARGUMENT;
  *out_ctx = (tt_context *)calloc(1, sizeof(tt_context));
  if (!*out_ctx) {
    tensor_set_error("allocation failed for context");
    return TT_STATUS_ALLOC_FAILED;
  }
  return TT_STATUS_OK;
}

void tt_context_destroy(tt_context *ctx) { free(ctx); }
const char *tt_last_error(const tt_context *ctx) {
  (void)ctx;
  return tensor_last_error();
}
void tt_clear_error(tt_context *ctx) {
  (void)ctx;
  tensor_clear_error();
}

tt_status tt_tensor_create(tt_context *ctx, int ndim, const int64_t *shape, tt_dtype dtype,
                           tt_device device, tt_tensor **out_tensor) {
  (void)ctx;
  if (!out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st =
      tensor_create(&out, ndim, shape, (tensor_dtype_t)dtype, (tensor_device_t)device);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_zeros(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                          tt_tensor **out_tensor) {
  (void)ctx;
  if (!out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_zeros(ndim, shape, (tensor_device_t)device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_ones(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                         tt_tensor **out_tensor) {
  (void)ctx;
  if (!out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_ones(ndim, shape, (tensor_device_t)device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_full(tt_context *ctx, int ndim, const int64_t *shape, float value, tt_device device,
                         tt_tensor **out_tensor) {
  (void)ctx;
  if (!out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_full(ndim, shape, value, (tensor_device_t)device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_rand(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                         uint64_t seed, tt_tensor **out_tensor) {
  (void)ctx;
  if (!out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_create(&out, ndim, shape, TENSOR_DTYPE_F32, (tensor_device_t)device);
  if (st != TENSOR_STATUS_OK) return map_status(st);

  float *host = (float *)malloc(out.bytes);
  if (!host) {
    tensor_destroy(&out);
    tensor_set_error("host allocation failed for random fill");
    return TT_STATUS_ALLOC_FAILED;
  }
  uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
  for (int64_t i = 0; i < out.numel; ++i) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    uint64_t z = state * 0x2545F4914F6CDD1DULL;
    host[i] = (float)((double)(z & 0x00FFFFFF) / (double)0x01000000);
  }
  st = tensor_memcpy_device(out.data, out.device, host, TENSOR_DEVICE_CPU, out.bytes);
  free(host);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(&out);
    return map_status(st);
  }
  return make_tensor_ptr(&out, out_tensor);
}

void tt_tensor_destroy(tt_tensor *tensor) {
  if (!tensor) return;
  tensor_destroy(&tensor->t);
  free(tensor);
}

tt_status tt_tensor_clone(tt_context *ctx, const tt_tensor *src, tt_tensor **out_tensor) {
  (void)ctx;
  if (!src || !out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_clone(&src->t, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_reshape(tt_context *ctx, const tt_tensor *src, int ndim, const int64_t *shape,
                            tt_tensor **out_tensor) {
  (void)ctx;
  if (!src || !out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_reshape(&src->t, ndim, shape, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_tensor_to_device(tt_context *ctx, const tt_tensor *src, tt_device device, tt_tensor **out_tensor) {
  (void)ctx;
  if (!src || !out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_to_device(&src->t, (tensor_device_t)device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  return make_tensor_ptr(&out, out_tensor);
}

int tt_tensor_ndim(const tt_tensor *tensor) { return tensor ? tensor->t.ndim : 0; }
int64_t tt_tensor_numel(const tt_tensor *tensor) { return tensor ? tensor->t.numel : 0; }
size_t tt_tensor_bytes(const tt_tensor *tensor) { return tensor ? tensor->t.bytes : 0; }
tt_dtype tt_tensor_dtype(const tt_tensor *tensor) { return tensor ? (tt_dtype)tensor->t.dtype : TT_DTYPE_F32; }
tt_device tt_tensor_device(const tt_tensor *tensor) { return tensor ? (tt_device)tensor->t.device : TT_DEVICE_CPU; }
const int64_t *tt_tensor_shape(const tt_tensor *tensor) { return tensor ? tensor->t.shape : NULL; }

tt_status tt_tensor_copy_from_host(tt_context *ctx, tt_tensor *dst, const float *src, size_t numel) {
  (void)ctx;
  if (!dst || !src) return TT_STATUS_INVALID_ARGUMENT;
  if (numel != (size_t)dst->t.numel) {
    tensor_set_error("copy_from_host numel mismatch: got=%zu expected=%lld", numel, (long long)dst->t.numel);
    return TT_STATUS_SHAPE_MISMATCH;
  }
  return map_status(tensor_memcpy_device(dst->t.data, dst->t.device, src, TENSOR_DEVICE_CPU, dst->t.bytes));
}

tt_status tt_tensor_copy_to_host(tt_context *ctx, const tt_tensor *src, float *dst, size_t numel) {
  (void)ctx;
  if (!src || !dst) return TT_STATUS_INVALID_ARGUMENT;
  if (numel != (size_t)src->t.numel) {
    tensor_set_error("copy_to_host numel mismatch: got=%zu expected=%lld", numel, (long long)src->t.numel);
    return TT_STATUS_SHAPE_MISMATCH;
  }
  return map_status(tensor_memcpy_device(dst, TENSOR_DEVICE_CPU, src->t.data, src->t.device, src->t.bytes));
}

static tt_status binary_op(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor,
                           tensor_status_t (*fn)(const tensor_t *, const tensor_t *, tensor_t *)) {
  (void)ctx;
  if (!a || !b || !out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_zeros(a->t.ndim, a->t.shape, a->t.device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = fn(&a->t, &b->t, &out);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(&out);
    return map_status(st);
  }
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_add(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor) {
  return binary_op(ctx, a, b, out_tensor, tensor_add);
}
tt_status tt_sub(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor) {
  return binary_op(ctx, a, b, out_tensor, tensor_sub);
}
tt_status tt_mul(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor) {
  return binary_op(ctx, a, b, out_tensor, tensor_mul);
}
tt_status tt_div(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor) {
  return binary_op(ctx, a, b, out_tensor, tensor_div);
}

static tt_status scalar_op(tt_context *ctx, const tt_tensor *a, float scalar, tt_tensor **out_tensor,
                           tensor_status_t (*fn)(const tensor_t *, float, tensor_t *)) {
  (void)ctx;
  if (!a || !out_tensor) return TT_STATUS_INVALID_ARGUMENT;
  tensor_t out = {0};
  tensor_status_t st = tensor_zeros(a->t.ndim, a->t.shape, a->t.device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = fn(&a->t, scalar, &out);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(&out);
    return map_status(st);
  }
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_add_scalar(tt_context *ctx, const tt_tensor *a, float scalar, tt_tensor **out_tensor) {
  return scalar_op(ctx, a, scalar, out_tensor, tensor_scalar_add);
}
tt_status tt_mul_scalar(tt_context *ctx, const tt_tensor *a, float scalar, tt_tensor **out_tensor) {
  return scalar_op(ctx, a, scalar, out_tensor, tensor_scalar_mul);
}

tt_status tt_sum(tt_context *ctx, const tt_tensor *a, float *out_value) {
  (void)ctx;
  if (!a || !out_value) return TT_STATUS_INVALID_ARGUMENT;
  int64_t shape[1] = {1};
  tensor_t tmp = {0};
  tensor_status_t st = tensor_zeros(1, shape, a->t.device, &tmp);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = tensor_sum(&a->t, &tmp);
  if (st == TENSOR_STATUS_OK) {
    st = tensor_memcpy_device(out_value, TENSOR_DEVICE_CPU, tmp.data, tmp.device, sizeof(float));
  }
  tensor_destroy(&tmp);
  return map_status(st);
}

tt_status tt_mean(tt_context *ctx, const tt_tensor *a, float *out_value) {
  (void)ctx;
  if (!a || !out_value) return TT_STATUS_INVALID_ARGUMENT;
  int64_t shape[1] = {1};
  tensor_t tmp = {0};
  tensor_status_t st = tensor_zeros(1, shape, a->t.device, &tmp);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = tensor_mean(&a->t, &tmp);
  if (st == TENSOR_STATUS_OK) {
    st = tensor_memcpy_device(out_value, TENSOR_DEVICE_CPU, tmp.data, tmp.device, sizeof(float));
  }
  tensor_destroy(&tmp);
  return map_status(st);
}

tt_status tt_transpose2d(tt_context *ctx, const tt_tensor *a, tt_tensor **out_tensor) {
  (void)ctx;
  if (!a || !out_tensor || a->t.ndim != 2) return TT_STATUS_INVALID_ARGUMENT;
  int64_t out_shape[2] = {a->t.shape[1], a->t.shape[0]};
  tensor_t out = {0};
  tensor_status_t st = tensor_zeros(2, out_shape, a->t.device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = tensor_transpose2d(&a->t, &out);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(&out);
    return map_status(st);
  }
  return make_tensor_ptr(&out, out_tensor);
}

tt_status tt_matmul(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor) {
  (void)ctx;
  if (!a || !b || !out_tensor || a->t.ndim != 2 || b->t.ndim != 2) return TT_STATUS_INVALID_ARGUMENT;
  int64_t out_shape[2] = {a->t.shape[0], b->t.shape[1]};
  tensor_t out = {0};
  tensor_status_t st = tensor_zeros(2, out_shape, a->t.device, &out);
  if (st != TENSOR_STATUS_OK) return map_status(st);
  st = tensor_matmul(&a->t, &b->t, &out);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(&out);
    return map_status(st);
  }
  return make_tensor_ptr(&out, out_tensor);
}
