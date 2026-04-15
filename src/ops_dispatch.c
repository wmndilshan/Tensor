#include "tensor/ops.h"

#include <string.h>

#include "internal/tensor_internal.h"

static int same_shape(const tensor_t *a, const tensor_t *b) {
  if (a->ndim != b->ndim) return 0;
  for (int i = 0; i < a->ndim; ++i) {
    if (a->shape[i] != b->shape[i]) return 0;
  }
  return 1;
}

tensor_status_t tensor_validate_unary(const tensor_t *a, tensor_t *out) {
  if (!a || !out) {
    tensor_set_error("null tensor in unary op");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->dtype != out->dtype) {
    tensor_set_error("dtype mismatch");
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }
  if (a->device != out->device) {
    tensor_set_error("device mismatch");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (a->numel != out->numel || !same_shape(a, out)) {
    tensor_set_error("shape mismatch in unary op");
    return TENSOR_STATUS_SHAPE_MISMATCH;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t tensor_validate_binary(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  if (!a || !b || !out) {
    tensor_set_error("null tensor in binary op");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->dtype != b->dtype || a->dtype != out->dtype) {
    tensor_set_error("dtype mismatch in binary op");
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }
  if (a->device != b->device || a->device != out->device) {
    tensor_set_error("device mismatch in binary op");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (!same_shape(a, b) || !same_shape(a, out)) {
    tensor_set_error("shape mismatch in binary op");
    return TENSOR_STATUS_SHAPE_MISMATCH;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t tensor_validate_matmul2d(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  if (!a || !b || !out) {
    tensor_set_error("null tensor in matmul");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->ndim != 2 || b->ndim != 2 || out->ndim != 2) {
    tensor_set_error("matmul requires 2D tensors");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->dtype != TENSOR_DTYPE_F32 || b->dtype != TENSOR_DTYPE_F32 || out->dtype != TENSOR_DTYPE_F32) {
    tensor_set_error("matmul supports float32 only");
    return TENSOR_STATUS_DTYPE_MISMATCH;
  }
  if (a->device != b->device || a->device != out->device) {
    tensor_set_error("matmul device mismatch");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (a->shape[1] != b->shape[0] || out->shape[0] != a->shape[0] || out->shape[1] != b->shape[1]) {
    tensor_set_error("matmul shape mismatch");
    return TENSOR_STATUS_SHAPE_MISMATCH;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t tensor_zeros(int ndim, const int64_t *shape, tensor_device_t device, tensor_t *out) {
  tensor_status_t st = tensor_create(out, ndim, shape, TENSOR_DTYPE_F32, device);
  if (st != TENSOR_STATUS_OK) return st;
  if (device == TENSOR_DEVICE_CPU) return cpu_tensor_fill(out, 0.0f);
  return cuda_tensor_fill(out, 0.0f);
}

tensor_status_t tensor_ones(int ndim, const int64_t *shape, tensor_device_t device, tensor_t *out) {
  tensor_status_t st = tensor_create(out, ndim, shape, TENSOR_DTYPE_F32, device);
  if (st != TENSOR_STATUS_OK) return st;
  if (device == TENSOR_DEVICE_CPU) return cpu_tensor_fill(out, 1.0f);
  return cuda_tensor_fill(out, 1.0f);
}

tensor_status_t tensor_full(int ndim, const int64_t *shape, float value, tensor_device_t device,
                            tensor_t *out) {
  tensor_status_t st = tensor_create(out, ndim, shape, TENSOR_DTYPE_F32, device);
  if (st != TENSOR_STATUS_OK) return st;
  if (device == TENSOR_DEVICE_CPU) return cpu_tensor_fill(out, value);
  return cuda_tensor_fill(out, value);
}

static tensor_status_t dispatch_binary(const tensor_t *a, const tensor_t *b, tensor_t *out, int op) {
  tensor_status_t st = tensor_validate_binary(a, b, out);
  if (st != TENSOR_STATUS_OK) return st;
  if (a->device == TENSOR_DEVICE_CPU) {
    if (op == 0) return cpu_add(a, b, out);
    if (op == 1) return cpu_sub(a, b, out);
    if (op == 2) return cpu_mul(a, b, out);
    return cpu_div(a, b, out);
  }
  if (a->device == TENSOR_DEVICE_CUDA) {
    if (op == 0) return cuda_add(a, b, out);
    if (op == 1) return cuda_sub(a, b, out);
    if (op == 2) return cuda_mul(a, b, out);
    return cuda_div(a, b, out);
  }
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t tensor_add(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return dispatch_binary(a, b, out, 0);
}
tensor_status_t tensor_sub(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return dispatch_binary(a, b, out, 1);
}
tensor_status_t tensor_mul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return dispatch_binary(a, b, out, 2);
}
tensor_status_t tensor_div(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  return dispatch_binary(a, b, out, 3);
}

tensor_status_t tensor_scalar_add(const tensor_t *a, float scalar, tensor_t *out) {
  tensor_status_t st = tensor_validate_unary(a, out);
  if (st != TENSOR_STATUS_OK) return st;
  if (a->device == TENSOR_DEVICE_CPU) return cpu_scalar_add(a, scalar, out);
  if (a->device == TENSOR_DEVICE_CUDA) return cuda_scalar_add(a, scalar, out);
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t tensor_scalar_mul(const tensor_t *a, float scalar, tensor_t *out) {
  tensor_status_t st = tensor_validate_unary(a, out);
  if (st != TENSOR_STATUS_OK) return st;
  if (a->device == TENSOR_DEVICE_CPU) return cpu_scalar_mul(a, scalar, out);
  if (a->device == TENSOR_DEVICE_CUDA) return cuda_scalar_mul(a, scalar, out);
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t tensor_sum(const tensor_t *a, tensor_t *out_scalar) {
  if (!a || !out_scalar || out_scalar->numel != 1 || out_scalar->ndim != 1 || out_scalar->shape[0] != 1) {
    tensor_set_error("sum output must be shape [1]");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->device != out_scalar->device) {
    tensor_set_error("sum device mismatch");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (a->device == TENSOR_DEVICE_CPU) return cpu_sum(a, out_scalar);
  if (a->device == TENSOR_DEVICE_CUDA) return cuda_sum(a, out_scalar);
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t tensor_mean(const tensor_t *a, tensor_t *out_scalar) {
  if (!a || !out_scalar || out_scalar->numel != 1 || out_scalar->ndim != 1 || out_scalar->shape[0] != 1) {
    tensor_set_error("mean output must be shape [1]");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->device != out_scalar->device) {
    tensor_set_error("mean device mismatch");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (a->device == TENSOR_DEVICE_CPU) return cpu_mean(a, out_scalar);
  if (a->device == TENSOR_DEVICE_CUDA) return cuda_mean(a, out_scalar);
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}

tensor_status_t tensor_transpose2d(const tensor_t *a, tensor_t *out) {
  if (!a || !out || a->ndim != 2 || out->ndim != 2) {
    tensor_set_error("transpose2d requires 2D tensors");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
  if (a->shape[0] != out->shape[1] || a->shape[1] != out->shape[0]) {
    tensor_set_error("transpose shape mismatch");
    return TENSOR_STATUS_SHAPE_MISMATCH;
  }
  if (a->device != out->device) {
    tensor_set_error("transpose device mismatch");
    return TENSOR_STATUS_DEVICE_MISMATCH;
  }
  if (a->device == TENSOR_DEVICE_CPU) return cpu_transpose2d(a, out);
  tensor_set_error("cuda transpose2d not implemented");
  return TENSOR_STATUS_NOT_IMPLEMENTED;
}

tensor_status_t tensor_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  tensor_status_t st = tensor_validate_matmul2d(a, b, out);
  if (st != TENSOR_STATUS_OK) return st;
  if (a->device == TENSOR_DEVICE_CPU) return cpu_matmul(a, b, out);
  if (a->device == TENSOR_DEVICE_CUDA) return cuda_matmul(a, b, out);
  tensor_set_error("unsupported device=%d", (int)a->device);
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
}
