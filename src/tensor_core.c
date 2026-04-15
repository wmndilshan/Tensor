#include "tensor/tensor.h"

#include <stdio.h>
#include <string.h>

#include "internal/tensor_internal.h"

tensor_status_t tensor_validate_shape(int ndim, const int64_t *shape, int64_t *numel_out) {
  if (!shape || !numel_out) {
    tensor_set_error("shape or output pointer is null");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (ndim <= 0 || ndim > TENSOR_MAX_NDIM) {
    tensor_set_error("ndim=%d invalid, max=%d", ndim, TENSOR_MAX_NDIM);
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  int64_t numel = 1;
  for (int i = 0; i < ndim; ++i) {
    if (shape[i] <= 0) {
      tensor_set_error("shape[%d]=%lld is invalid", i, (long long)shape[i]);
      return TENSOR_STATUS_INVALID_ARGUMENT;
    }
    numel *= shape[i];
  }
  *numel_out = numel;
  return TENSOR_STATUS_OK;
}

void tensor_compute_contiguous_strides(int ndim, const int64_t *shape, int64_t *strides) {
  strides[ndim - 1] = 1;
  for (int i = ndim - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
}

int tensor_is_contiguous(const tensor_t *t) {
  if (!t || t->ndim <= 0) {
    return 0;
  }
  int64_t expected[TENSOR_MAX_NDIM] = {0};
  tensor_compute_contiguous_strides(t->ndim, t->shape, expected);
  for (int i = 0; i < t->ndim; ++i) {
    if (t->strides[i] != expected[i]) {
      return 0;
    }
  }
  return 1;
}

static void tensor_init_meta(tensor_t *t) {
  t->data = NULL;
  t->ndim = 0;
  t->numel = 0;
  t->bytes = 0;
  t->dtype = TENSOR_DTYPE_F32;
  t->device = TENSOR_DEVICE_CPU;
  t->owns_data = 0;
  memset(t->shape, 0, sizeof(t->shape));
  memset(t->strides, 0, sizeof(t->strides));
}

tensor_status_t tensor_wrap(tensor_t *out, void *data, int ndim, const int64_t *shape,
                            tensor_dtype_t dtype, tensor_device_t device, int owns_data) {
  if (!out || !data || !shape) {
    tensor_set_error("tensor_wrap got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  int64_t numel = 0;
  tensor_status_t st = tensor_validate_shape(ndim, shape, &numel);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  size_t item_size = tensor_dtype_size(dtype);
  if (item_size == 0) {
    tensor_set_error("unsupported dtype=%d", (int)dtype);
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }

  tensor_init_meta(out);
  out->data = data;
  out->ndim = ndim;
  out->numel = numel;
  out->bytes = (size_t)numel * item_size;
  out->dtype = dtype;
  out->device = device;
  out->owns_data = owns_data ? 1 : 0;
  memcpy(out->shape, shape, sizeof(int64_t) * (size_t)ndim);
  tensor_compute_contiguous_strides(ndim, shape, out->strides);
  return TENSOR_STATUS_OK;
}

tensor_status_t tensor_create(tensor_t *out, int ndim, const int64_t *shape, tensor_dtype_t dtype,
                              tensor_device_t device) {
  if (!out || !shape) {
    tensor_set_error("tensor_create got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  int64_t numel = 0;
  tensor_status_t st = tensor_validate_shape(ndim, shape, &numel);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  size_t item_size = tensor_dtype_size(dtype);
  if (item_size == 0) {
    tensor_set_error("unsupported dtype=%d", (int)dtype);
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }

  tensor_init_meta(out);
  out->ndim = ndim;
  out->numel = numel;
  out->bytes = (size_t)numel * item_size;
  out->dtype = dtype;
  out->device = device;
  out->owns_data = 1;
  memcpy(out->shape, shape, sizeof(int64_t) * (size_t)ndim);
  tensor_compute_contiguous_strides(ndim, shape, out->strides);

  out->data = tensor_alloc_device(out->bytes, device);
  if (!out->data) {
    tensor_init_meta(out);
    if (tensor_last_error()[0] == '\0') {
      tensor_set_error("allocation failed for %zu bytes", out->bytes);
    }
    return TENSOR_STATUS_ALLOC_FAILED;
  }
  return TENSOR_STATUS_OK;
}

void tensor_destroy(tensor_t *t) {
  if (!t) {
    return;
  }
  if (t->owns_data && t->data) {
    tensor_free_device(t->data, t->device);
  }
  tensor_init_meta(t);
}

tensor_status_t tensor_clone(const tensor_t *src, tensor_t *out) {
  if (!src || !out) {
    tensor_set_error("tensor_clone got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  tensor_status_t st = tensor_create(out, src->ndim, src->shape, src->dtype, src->device);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  st = tensor_memcpy_device(out->data, out->device, src->data, src->device, src->bytes);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(out);
  }
  return st;
}

tensor_status_t tensor_reshape(const tensor_t *src, int ndim, const int64_t *shape, tensor_t *out_view) {
  if (!src || !shape || !out_view) {
    tensor_set_error("tensor_reshape got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (!tensor_is_contiguous(src)) {
    tensor_set_error("reshape currently supports contiguous tensors only");
    return TENSOR_STATUS_NOT_CONTIGUOUS;
  }
  int64_t new_numel = 0;
  tensor_status_t st = tensor_validate_shape(ndim, shape, &new_numel);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  if (new_numel != src->numel) {
    tensor_set_error("reshape numel mismatch: src=%lld dst=%lld", (long long)src->numel,
                     (long long)new_numel);
    return TENSOR_STATUS_SHAPE_MISMATCH;
  }
  *out_view = *src;
  out_view->ndim = ndim;
  out_view->owns_data = 0;
  memset(out_view->shape, 0, sizeof(out_view->shape));
  memset(out_view->strides, 0, sizeof(out_view->strides));
  memcpy(out_view->shape, shape, sizeof(int64_t) * (size_t)ndim);
  tensor_compute_contiguous_strides(ndim, shape, out_view->strides);
  return TENSOR_STATUS_OK;
}

tensor_status_t tensor_contiguous(const tensor_t *src, tensor_t *out) {
  if (!src || !out) {
    tensor_set_error("tensor_contiguous got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (tensor_is_contiguous(src)) {
    return tensor_clone(src, out);
  }
  tensor_set_error("non-contiguous copies are not implemented yet");
  return TENSOR_STATUS_NOT_IMPLEMENTED;
}

tensor_status_t tensor_to_device(const tensor_t *src, tensor_device_t device, tensor_t *out) {
  if (!src || !out) {
    tensor_set_error("tensor_to_device got null argument");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (src->device == device) {
    return tensor_clone(src, out);
  }
  tensor_status_t st = tensor_create(out, src->ndim, src->shape, src->dtype, device);
  if (st != TENSOR_STATUS_OK) {
    return st;
  }
  st = tensor_memcpy_device(out->data, out->device, src->data, src->device, src->bytes);
  if (st != TENSOR_STATUS_OK) {
    tensor_destroy(out);
  }
  return st;
}

static void tensor_print_header(const tensor_t *t) {
  printf("Tensor(shape=[");
  for (int i = 0; i < t->ndim; ++i) {
    printf("%lld%s", (long long)t->shape[i], (i + 1 == t->ndim ? "" : ", "));
  }
  printf("], dtype=f32, device=%s)\n", t->device == TENSOR_DEVICE_CPU ? "cpu" : "cuda");
}

void tensor_print(const tensor_t *t, int max_elems) {
  if (!t) {
    printf("<null tensor>\n");
    return;
  }
  tensor_print_header(t);
  if (max_elems <= 0) {
    max_elems = 16;
  }

  int64_t count = t->numel < max_elems ? t->numel : max_elems;
  float *host = NULL;
  tensor_t tmp = {0};
  if (t->device == TENSOR_DEVICE_CPU) {
    host = (float *)t->data;
  } else {
    if (tensor_to_device(t, TENSOR_DEVICE_CPU, &tmp) != TENSOR_STATUS_OK) {
      printf("  <print failed: %s>\n", tensor_last_error());
      return;
    }
    host = (float *)tmp.data;
  }

  printf("[");
  for (int64_t i = 0; i < count; ++i) {
    printf("%.6f%s", host[i], i + 1 == count ? "" : ", ");
  }
  if (count < t->numel) {
    printf(", ...");
  }
  printf("]\n");
  if (tmp.data) {
    tensor_destroy(&tmp);
  }
}
