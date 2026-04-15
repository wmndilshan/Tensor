#ifndef TENSOR_ERROR_H
#define TENSOR_ERROR_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum tensor_status_t {
  TENSOR_STATUS_OK = 0,
  TENSOR_STATUS_INVALID_ARGUMENT = 1,
  TENSOR_STATUS_SHAPE_MISMATCH = 2,
  TENSOR_STATUS_DTYPE_MISMATCH = 3,
  TENSOR_STATUS_DEVICE_MISMATCH = 4,
  TENSOR_STATUS_UNSUPPORTED_DEVICE = 5,
  TENSOR_STATUS_ALLOC_FAILED = 6,
  TENSOR_STATUS_CUDA_ERROR = 7,
  TENSOR_STATUS_NOT_CONTIGUOUS = 8,
  TENSOR_STATUS_NOT_IMPLEMENTED = 9
} tensor_status_t;

const char *tensor_last_error(void);
void tensor_clear_error(void);
void tensor_set_error(const char *fmt, ...);

#ifdef __cplusplus
}
#endif

#endif
