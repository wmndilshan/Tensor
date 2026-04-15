#include <stdio.h>

#include "tinytensor.h"

static void check(tt_context* ctx, tt_status st, const char* where) {
  if (st != TT_STATUS_OK) {
    printf("%s failed: %s\n", where, tt_last_error(ctx));
  }
}

int main() {
  tt_context* ctx = NULL;
  check(ctx, tt_context_create(&ctx), "context_create");

  int64_t a_shape[2] = {2, 3};
  int64_t b_shape[2] = {3, 2};
  tt_tensor *a = NULL, *b = NULL, *c = NULL;
  check(ctx, tt_tensor_ones(ctx, 2, a_shape, TT_DEVICE_CPU, &a), "ones a");
  check(ctx, tt_tensor_ones(ctx, 2, b_shape, TT_DEVICE_CPU, &b), "ones b");
  check(ctx, tt_matmul(ctx, a, b, &c), "matmul");

  float host[4] = {0};
  check(ctx, tt_tensor_copy_to_host(ctx, c, host, 4), "copy_to_host");
  printf("matmul result: [%.2f, %.2f, %.2f, %.2f]\n", host[0], host[1], host[2], host[3]);

  tt_tensor_destroy(a);
  tt_tensor_destroy(b);
  tt_tensor_destroy(c);
  tt_context_destroy(ctx);
  return 0;
}
