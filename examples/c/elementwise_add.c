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

  int64_t shape[2] = {2, 3};
  tt_tensor *a = NULL, *b = NULL, *c = NULL;
  check(ctx, tt_tensor_ones(ctx, 2, shape, TT_DEVICE_CPU, &a), "ones a");
  check(ctx, tt_tensor_full(ctx, 2, shape, 2.0f, TT_DEVICE_CPU, &b), "full b");
  check(ctx, tt_add(ctx, a, b, &c), "add");

  float host[6] = {0};
  check(ctx, tt_tensor_copy_to_host(ctx, c, host, 6), "copy_to_host");
  printf("c = [");
  for (int i = 0; i < 6; ++i) printf("%.2f%s", host[i], i == 5 ? "" : ", ");
  printf("]\n");

  tt_tensor_destroy(a);
  tt_tensor_destroy(b);
  tt_tensor_destroy(c);
  tt_context_destroy(ctx);
  return 0;
}
