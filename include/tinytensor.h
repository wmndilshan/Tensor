#ifndef TINYTENSOR_H
#define TINYTENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TT_MAX_NDIM 8

typedef struct tt_context tt_context;
typedef struct tt_tensor tt_tensor;

typedef enum tt_status {
  TT_STATUS_OK = 0,
  TT_STATUS_INVALID_ARGUMENT = 1,
  TT_STATUS_SHAPE_MISMATCH = 2,
  TT_STATUS_DTYPE_MISMATCH = 3,
  TT_STATUS_DEVICE_MISMATCH = 4,
  TT_STATUS_UNSUPPORTED_DEVICE = 5,
  TT_STATUS_ALLOC_FAILED = 6,
  TT_STATUS_CUDA_ERROR = 7,
  TT_STATUS_NOT_CONTIGUOUS = 8,
  TT_STATUS_NOT_IMPLEMENTED = 9
} tt_status;

typedef enum tt_dtype {
  TT_DTYPE_F32 = 0
} tt_dtype;

typedef enum tt_device {
  TT_DEVICE_CPU = 0,
  TT_DEVICE_CUDA = 1
} tt_device;

tt_status tt_context_create(tt_context **out_ctx);
void tt_context_destroy(tt_context *ctx);
const char *tt_last_error(const tt_context *ctx);
void tt_clear_error(tt_context *ctx);

tt_status tt_tensor_create(tt_context *ctx, int ndim, const int64_t *shape, tt_dtype dtype,
                           tt_device device, tt_tensor **out_tensor);
tt_status tt_tensor_zeros(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                          tt_tensor **out_tensor);
tt_status tt_tensor_ones(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                         tt_tensor **out_tensor);
tt_status tt_tensor_full(tt_context *ctx, int ndim, const int64_t *shape, float value, tt_device device,
                         tt_tensor **out_tensor);
tt_status tt_tensor_rand(tt_context *ctx, int ndim, const int64_t *shape, tt_device device,
                         uint64_t seed, tt_tensor **out_tensor);
void tt_tensor_destroy(tt_tensor *tensor);

tt_status tt_tensor_clone(tt_context *ctx, const tt_tensor *src, tt_tensor **out_tensor);
tt_status tt_tensor_reshape(tt_context *ctx, const tt_tensor *src, int ndim, const int64_t *shape,
                            tt_tensor **out_tensor);
tt_status tt_tensor_to_device(tt_context *ctx, const tt_tensor *src, tt_device device, tt_tensor **out_tensor);

int tt_tensor_ndim(const tt_tensor *tensor);
int64_t tt_tensor_numel(const tt_tensor *tensor);
size_t tt_tensor_bytes(const tt_tensor *tensor);
tt_dtype tt_tensor_dtype(const tt_tensor *tensor);
tt_device tt_tensor_device(const tt_tensor *tensor);
const int64_t *tt_tensor_shape(const tt_tensor *tensor);

tt_status tt_tensor_copy_from_host(tt_context *ctx, tt_tensor *dst, const float *src, size_t numel);
tt_status tt_tensor_copy_to_host(tt_context *ctx, const tt_tensor *src, float *dst, size_t numel);

tt_status tt_add(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor);
tt_status tt_sub(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor);
tt_status tt_mul(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor);
tt_status tt_div(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor);

tt_status tt_add_scalar(tt_context *ctx, const tt_tensor *a, float scalar, tt_tensor **out_tensor);
tt_status tt_mul_scalar(tt_context *ctx, const tt_tensor *a, float scalar, tt_tensor **out_tensor);

tt_status tt_sum(tt_context *ctx, const tt_tensor *a, float *out_value);
tt_status tt_mean(tt_context *ctx, const tt_tensor *a, float *out_value);

tt_status tt_transpose2d(tt_context *ctx, const tt_tensor *a, tt_tensor **out_tensor);
tt_status tt_matmul(tt_context *ctx, const tt_tensor *a, const tt_tensor *b, tt_tensor **out_tensor);

#ifdef __cplusplus
}
#endif

#endif
