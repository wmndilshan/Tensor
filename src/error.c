#include "tensor/error.h"

#include <stdarg.h>
#include <stdio.h>

static _Thread_local char g_tensor_last_error[512];

const char *tensor_last_error(void) { return g_tensor_last_error; }

void tensor_clear_error(void) { g_tensor_last_error[0] = '\0'; }

void tensor_set_error(const char *fmt, ...) {
  va_list args;
  va_start(args, fmt);
  (void)vsnprintf(g_tensor_last_error, sizeof(g_tensor_last_error), fmt, args);
  va_end(args);
}
