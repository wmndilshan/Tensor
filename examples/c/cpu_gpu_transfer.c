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

  int64_t shape[1] = {8};
  tt_tensor *cpu = NULL, *gpu = NULL, *cpu2 = NULL;
  check(ctx, tt_tensor_rand(ctx, 1, shape, TT_DEVICE_CPU, 123, &cpu), "rand cpu");
  check(ctx, tt_tensor_to_device(ctx, cpu, TT_DEVICE_CUDA, &gpu), "to cuda");
  if (!gpu) {
    printf("CUDA unavailable. CPU tensor created successfully.\n");
    tt_tensor_destroy(cpu);
    tt_context_destroy(ctx);
    return 0;
  }
  check(ctx, tt_tensor_to_device(ctx, gpu, TT_DEVICE_CPU, &cpu2), "back to cpu");
  float host[8] = {0};
  check(ctx, tt_tensor_copy_to_host(ctx, cpu2, host, 8), "copy_to_host");
  printf("round-trip first value: %.6f\n", host[0]);

  tt_tensor_destroy(cpu);
  tt_tensor_destroy(gpu);
  tt_tensor_destroy(cpu2);
  tt_context_destroy(ctx);
  return 0;
}
