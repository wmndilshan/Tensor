#include "internal/tensor_internal.h"

#include <stdlib.h>
#include <string.h>

#ifdef TENSOR_USE_CUDA
#include <cuda_runtime.h>
#endif

size_t tensor_dtype_size(tensor_dtype_t dtype) {
  switch (dtype) {
    case TENSOR_DTYPE_F32:
      return sizeof(float);
    default:
      return 0;
  }
}

void *tensor_alloc_device(size_t bytes, tensor_device_t device) {
  if (bytes == 0) {
    return NULL;
  }
  if (device == TENSOR_DEVICE_CPU) {
    return malloc(bytes);
  }
#ifdef TENSOR_USE_CUDA
  if (device == TENSOR_DEVICE_CUDA) {
    void *ptr = NULL;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
      tensor_set_error("cudaMalloc failed: %s", cudaGetErrorString(err));
      return NULL;
    }
    return ptr;
  }
#endif
  tensor_set_error("unsupported device %d for allocation", (int)device);
  return NULL;
}

void tensor_free_device(void *ptr, tensor_device_t device) {
  if (!ptr) {
    return;
  }
  if (device == TENSOR_DEVICE_CPU) {
    free(ptr);
    return;
  }
#ifdef TENSOR_USE_CUDA
  if (device == TENSOR_DEVICE_CUDA) {
    (void)cudaFree(ptr);
    return;
  }
#endif
}

tensor_status_t tensor_memcpy_device(void *dst, tensor_device_t dst_device, const void *src,
                                     tensor_device_t src_device, size_t bytes) {
  if (bytes == 0) {
    return TENSOR_STATUS_OK;
  }
  if (!dst || !src) {
    tensor_set_error("memcpy got null pointer");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }

  if (dst_device == TENSOR_DEVICE_CPU && src_device == TENSOR_DEVICE_CPU) {
    memcpy(dst, src, bytes);
    return TENSOR_STATUS_OK;
  }
#ifdef TENSOR_USE_CUDA
  enum cudaMemcpyKind kind;
  if (dst_device == TENSOR_DEVICE_CUDA && src_device == TENSOR_DEVICE_CPU) {
    kind = cudaMemcpyHostToDevice;
  } else if (dst_device == TENSOR_DEVICE_CPU && src_device == TENSOR_DEVICE_CUDA) {
    kind = cudaMemcpyDeviceToHost;
  } else if (dst_device == TENSOR_DEVICE_CUDA && src_device == TENSOR_DEVICE_CUDA) {
    kind = cudaMemcpyDeviceToDevice;
  } else {
    tensor_set_error("unsupported memcpy device route %d <- %d", (int)dst_device, (int)src_device);
    return TENSOR_STATUS_UNSUPPORTED_DEVICE;
  }
  cudaError_t err = cudaMemcpy(dst, src, bytes, kind);
  if (err != cudaSuccess) {
    tensor_set_error("cudaMemcpy failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }
  return TENSOR_STATUS_OK;
#else
  tensor_set_error("CUDA support disabled at build time");
  return TENSOR_STATUS_UNSUPPORTED_DEVICE;
#endif
}
