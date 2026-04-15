#include "internal/tensor_internal.h"

#ifdef __AVX2__
#include <immintrin.h>
#endif

// Optional low-level example: contiguous vector add with AVX2.
tensor_status_t cpu_vec_add_avx2(const float *a, const float *b, float *out, int64_t n) {
  if (!a || !b || !out) {
    tensor_set_error("cpu_vec_add_avx2 null pointer");
    return TENSOR_STATUS_INVALID_ARGUMENT;
  }
#ifdef __AVX2__
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
  }
  for (; i < n; ++i) out[i] = a[i] + b[i];
#else
  for (int64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
#endif
  return TENSOR_STATUS_OK;
}
