#include "internal/tensor_internal.h"

#include <cuda_runtime.h>
#include <stdlib.h>

static tensor_status_t check_cuda(cudaError_t err, const char *ctx) {
  if (err != cudaSuccess) {
    tensor_set_error("%s failed: %s", ctx, cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }
  return TENSOR_STATUS_OK;
}

__global__ void fill_kernel(float *dst, float value, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)blockDim.x * gridDim.x;
  for (int64_t i = idx; i < n; i += stride) dst[i] = value;
}

template <int Op>
__global__ void binary_kernel(const float *a, const float *b, float *out, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)blockDim.x * gridDim.x;
  for (int64_t i = idx; i < n; i += stride) {
    if (Op == 0) out[i] = a[i] + b[i];
    if (Op == 1) out[i] = a[i] - b[i];
    if (Op == 2) out[i] = a[i] * b[i];
    if (Op == 3) out[i] = a[i] / b[i];
  }
}

template <int Op>
__global__ void scalar_kernel(const float *a, float s, float *out, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)blockDim.x * gridDim.x;
  for (int64_t i = idx; i < n; i += stride) {
    if (Op == 0) out[i] = a[i] + s;
    if (Op == 1) out[i] = a[i] * s;
  }
}

__global__ void reduce_sum_kernel(const float *x, float *partial, int64_t n) {
  extern __shared__ float smem[];
  int tid = threadIdx.x;
  int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;
  float v = (i < n) ? x[i] : 0.0f;
  smem[tid] = v;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (tid < offset) smem[tid] += smem[tid + offset];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = smem[0];
}

__global__ void matmul_kernel_basic(const float *a, const float *b, float *c, int m, int k, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < m && col < n) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) sum += a[row * k + i] * b[i * n + col];
    c[row * n + col] = sum;
  }
}

static tensor_status_t launch_binary(const tensor_t *a, const tensor_t *b, tensor_t *out, int op) {
  int threads = 256;
  int blocks = (int)((a->numel + threads - 1) / threads);
  if (blocks > 1024) blocks = 1024;
  if (op == 0) binary_kernel<0><<<blocks, threads>>>((float *)a->data, (float *)b->data, (float *)out->data, a->numel);
  if (op == 1) binary_kernel<1><<<blocks, threads>>>((float *)a->data, (float *)b->data, (float *)out->data, a->numel);
  if (op == 2) binary_kernel<2><<<blocks, threads>>>((float *)a->data, (float *)b->data, (float *)out->data, a->numel);
  if (op == 3) binary_kernel<3><<<blocks, threads>>>((float *)a->data, (float *)b->data, (float *)out->data, a->numel);
  return check_cuda(cudaGetLastError(), "binary kernel launch");
}

tensor_status_t cuda_tensor_fill(tensor_t *t, float value) {
  int threads = 256;
  int blocks = (int)((t->numel + threads - 1) / threads);
  if (blocks > 1024) blocks = 1024;
  fill_kernel<<<blocks, threads>>>((float *)t->data, value, t->numel);
  return check_cuda(cudaGetLastError(), "fill kernel launch");
}
tensor_status_t cuda_add(const tensor_t *a, const tensor_t *b, tensor_t *out) { return launch_binary(a, b, out, 0); }
tensor_status_t cuda_sub(const tensor_t *a, const tensor_t *b, tensor_t *out) { return launch_binary(a, b, out, 1); }
tensor_status_t cuda_mul(const tensor_t *a, const tensor_t *b, tensor_t *out) { return launch_binary(a, b, out, 2); }
tensor_status_t cuda_div(const tensor_t *a, const tensor_t *b, tensor_t *out) { return launch_binary(a, b, out, 3); }

tensor_status_t cuda_scalar_add(const tensor_t *a, float scalar, tensor_t *out) {
  int threads = 256;
  int blocks = (int)((a->numel + threads - 1) / threads);
  if (blocks > 1024) blocks = 1024;
  scalar_kernel<0><<<blocks, threads>>>((float *)a->data, scalar, (float *)out->data, a->numel);
  return check_cuda(cudaGetLastError(), "scalar add kernel launch");
}

tensor_status_t cuda_scalar_mul(const tensor_t *a, float scalar, tensor_t *out) {
  int threads = 256;
  int blocks = (int)((a->numel + threads - 1) / threads);
  if (blocks > 1024) blocks = 1024;
  scalar_kernel<1><<<blocks, threads>>>((float *)a->data, scalar, (float *)out->data, a->numel);
  return check_cuda(cudaGetLastError(), "scalar mul kernel launch");
}

tensor_status_t cuda_sum(const tensor_t *a, tensor_t *out_scalar) {
  int threads = 256;
  int blocks = (int)((a->numel + threads - 1) / threads);
  if (blocks < 1) blocks = 1;
  if (blocks > 1024) blocks = 1024;

  float *partial = NULL;
  cudaError_t err = cudaMalloc(&partial, (size_t)blocks * sizeof(float));
  if (err != cudaSuccess) {
    tensor_set_error("cudaMalloc(partial) failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }

  reduce_sum_kernel<<<blocks, threads, (size_t)threads * sizeof(float)>>>((float *)a->data, partial, a->numel);
  tensor_status_t st = check_cuda(cudaGetLastError(), "reduce sum kernel launch");
  if (st != TENSOR_STATUS_OK) {
    cudaFree(partial);
    return st;
  }

  float *host_partial = (float *)malloc((size_t)blocks * sizeof(float));
  if (!host_partial) {
    cudaFree(partial);
    tensor_set_error("host allocation failed for partial reduction");
    return TENSOR_STATUS_ALLOC_FAILED;
  }
  err = cudaMemcpy(host_partial, partial, (size_t)blocks * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(partial);
  if (err != cudaSuccess) {
    free(host_partial);
    tensor_set_error("cudaMemcpy(partial) failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }

  float sum = 0.0f;
  for (int i = 0; i < blocks; ++i) sum += host_partial[i];
  free(host_partial);

  err = cudaMemcpy(out_scalar->data, &sum, sizeof(float), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    tensor_set_error("cudaMemcpy(sum) failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cuda_mean(const tensor_t *a, tensor_t *out_scalar) {
  tensor_status_t st = cuda_sum(a, out_scalar);
  if (st != TENSOR_STATUS_OK) return st;
  float value = 0.0f;
  cudaError_t err = cudaMemcpy(&value, out_scalar->data, sizeof(float), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    tensor_set_error("cudaMemcpy(mean read) failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }
  value /= (float)a->numel;
  err = cudaMemcpy(out_scalar->data, &value, sizeof(float), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    tensor_set_error("cudaMemcpy(mean write) failed: %s", cudaGetErrorString(err));
    return TENSOR_STATUS_CUDA_ERROR;
  }
  return TENSOR_STATUS_OK;
}

tensor_status_t cuda_matmul(const tensor_t *a, const tensor_t *b, tensor_t *out) {
  int m = (int)a->shape[0];
  int k = (int)a->shape[1];
  int n = (int)b->shape[1];
  dim3 block(16, 16);
  dim3 grid((unsigned int)((n + block.x - 1) / block.x), (unsigned int)((m + block.y - 1) / block.y));
  matmul_kernel_basic<<<grid, block>>>((float *)a->data, (float *)b->data, (float *)out->data, m, k, n);
  return check_cuda(cudaGetLastError(), "matmul kernel launch");
}
