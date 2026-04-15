#ifndef TENSOR_TENSOR_H
#define TENSOR_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include "tensor/error.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TENSOR_MAX_NDIM 8

typedef enum tensor_dtype_t {
  TENSOR_DTYPE_F32 = 0
} tensor_dtype_t;

typedef enum tensor_device_t {
  TENSOR_DEVICE_CPU = 0,
  TENSOR_DEVICE_CUDA = 1
} tensor_device_t;

typedef struct tensor_t {
  void *data;
  int ndim;
  int64_t shape[TENSOR_MAX_NDIM];
  int64_t strides[TENSOR_MAX_NDIM];
  int64_t numel;
  size_t bytes;
  tensor_dtype_t dtype;
  tensor_device_t device;
  int owns_data;
} tensor_t;

tensor_status_t tensor_create(tensor_t *out, int ndim, const int64_t *shape,
                              tensor_dtype_t dtype, tensor_device_t device);
tensor_status_t tensor_wrap(tensor_t *out, void *data, int ndim, const int64_t *shape,
                            tensor_dtype_t dtype, tensor_device_t device, int owns_data);
void tensor_destroy(tensor_t *t);

tensor_status_t tensor_clone(const tensor_t *src, tensor_t *out);
tensor_status_t tensor_reshape(const tensor_t *src, int ndim, const int64_t *shape,
                               tensor_t *out_view);
tensor_status_t tensor_contiguous(const tensor_t *src, tensor_t *out);

tensor_status_t tensor_zeros(int ndim, const int64_t *shape, tensor_device_t device, tensor_t *out);
tensor_status_t tensor_ones(int ndim, const int64_t *shape, tensor_device_t device, tensor_t *out);
tensor_status_t tensor_full(int ndim, const int64_t *shape, float value, tensor_device_t device,
                            tensor_t *out);

tensor_status_t tensor_to_device(const tensor_t *src, tensor_device_t device, tensor_t *out);
void tensor_print(const tensor_t *t, int max_elems);

#ifdef __cplusplus
}
#endif

#endif
