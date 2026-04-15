#include <jni.h>

#include <stdlib.h>

#include "tinytensor.h"

static void throw_runtime(JNIEnv* env, const char* msg) {
  jclass ex = (*env)->FindClass(env, "java/lang/RuntimeException");
  if (ex) (*env)->ThrowNew(env, ex, msg ? msg : "native error");
}

static int64_t* copy_shape(JNIEnv* env, jlongArray arr, int* out_ndim) {
  jsize n = (*env)->GetArrayLength(env, arr);
  if (n <= 0 || n > TT_MAX_NDIM) return NULL;
  int64_t* shape = (int64_t*)malloc((size_t)n * sizeof(int64_t));
  if (!shape) return NULL;
  jlong* elems = (*env)->GetLongArrayElements(env, arr, NULL);
  for (jsize i = 0; i < n; ++i) shape[i] = (int64_t)elems[i];
  (*env)->ReleaseLongArrayElements(env, arr, elems, JNI_ABORT);
  *out_ndim = (int)n;
  return shape;
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_contextCreate(JNIEnv* env, jclass cls) {
  (void)cls;
  tt_context* ctx = NULL;
  if (tt_context_create(&ctx) != TT_STATUS_OK) {
    throw_runtime(env, "failed to create context");
    return 0;
  }
  return (jlong)(intptr_t)ctx;
}

JNIEXPORT void JNICALL Java_com_tinytensor_Native_contextDestroy(JNIEnv* env, jclass cls, jlong ctx) {
  (void)env;
  (void)cls;
  tt_context_destroy((tt_context*)(intptr_t)ctx);
}

JNIEXPORT jstring JNICALL Java_com_tinytensor_Native_lastError(JNIEnv* env, jclass cls, jlong ctx) {
  (void)cls;
  const char* s = tt_last_error((tt_context*)(intptr_t)ctx);
  return (*env)->NewStringUTF(env, s ? s : "");
}

static jlong create_tensor(JNIEnv* env, tt_status st, tt_context* ctx, tt_tensor* t) {
  if (st != TT_STATUS_OK) {
    throw_runtime(env, tt_last_error(ctx));
    return 0;
  }
  return (jlong)(intptr_t)t;
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_tensorZeros(JNIEnv* env, jclass cls, jlong ctx_h, jlongArray shape,
                                                               jint device) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  int ndim = 0;
  int64_t* shp = copy_shape(env, shape, &ndim);
  if (!shp) {
    throw_runtime(env, "invalid shape");
    return 0;
  }
  tt_tensor* out = NULL;
  tt_status st = tt_tensor_zeros(ctx, ndim, shp, (tt_device)device, &out);
  free(shp);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_tensorOnes(JNIEnv* env, jclass cls, jlong ctx_h, jlongArray shape,
                                                              jint device) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  int ndim = 0;
  int64_t* shp = copy_shape(env, shape, &ndim);
  if (!shp) {
    throw_runtime(env, "invalid shape");
    return 0;
  }
  tt_tensor* out = NULL;
  tt_status st = tt_tensor_ones(ctx, ndim, shp, (tt_device)device, &out);
  free(shp);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_tensorFull(JNIEnv* env, jclass cls, jlong ctx_h, jlongArray shape,
                                                              jfloat value, jint device) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  int ndim = 0;
  int64_t* shp = copy_shape(env, shape, &ndim);
  if (!shp) {
    throw_runtime(env, "invalid shape");
    return 0;
  }
  tt_tensor* out = NULL;
  tt_status st = tt_tensor_full(ctx, ndim, shp, value, (tt_device)device, &out);
  free(shp);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_tensorRand(JNIEnv* env, jclass cls, jlong ctx_h, jlongArray shape,
                                                              jint device, jlong seed) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  int ndim = 0;
  int64_t* shp = copy_shape(env, shape, &ndim);
  if (!shp) {
    throw_runtime(env, "invalid shape");
    return 0;
  }
  tt_tensor* out = NULL;
  tt_status st = tt_tensor_rand(ctx, ndim, shp, (tt_device)device, (uint64_t)seed, &out);
  free(shp);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT void JNICALL Java_com_tinytensor_Native_tensorDestroy(JNIEnv* env, jclass cls, jlong tensor_h) {
  (void)env;
  (void)cls;
  tt_tensor_destroy((tt_tensor*)(intptr_t)tensor_h);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_tensorTo(JNIEnv* env, jclass cls, jlong ctx_h, jlong tensor_h, jint device) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  tt_tensor* out = NULL;
  tt_status st = tt_tensor_to_device(ctx, (tt_tensor*)(intptr_t)tensor_h, (tt_device)device, &out);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jint JNICALL Java_com_tinytensor_Native_ndim(JNIEnv* env, jclass cls, jlong tensor_h) {
  (void)env; (void)cls;
  return (jint)tt_tensor_ndim((tt_tensor*)(intptr_t)tensor_h);
}

JNIEXPORT jlongArray JNICALL Java_com_tinytensor_Native_shape(JNIEnv* env, jclass cls, jlong tensor_h) {
  (void)cls;
  tt_tensor* t = (tt_tensor*)(intptr_t)tensor_h;
  int ndim = tt_tensor_ndim(t);
  const int64_t* shp = tt_tensor_shape(t);
  jlongArray arr = (*env)->NewLongArray(env, ndim);
  jlong tmp[TT_MAX_NDIM];
  for (int i = 0; i < ndim; ++i) tmp[i] = (jlong)shp[i];
  (*env)->SetLongArrayRegion(env, arr, 0, ndim, tmp);
  return arr;
}

JNIEXPORT jint JNICALL Java_com_tinytensor_Native_device(JNIEnv* env, jclass cls, jlong tensor_h) {
  (void)env; (void)cls;
  return (jint)tt_tensor_device((tt_tensor*)(intptr_t)tensor_h);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_numel(JNIEnv* env, jclass cls, jlong tensor_h) {
  (void)env; (void)cls;
  return (jlong)tt_tensor_numel((tt_tensor*)(intptr_t)tensor_h);
}

JNIEXPORT jfloatArray JNICALL Java_com_tinytensor_Native_toFloatArray(JNIEnv* env, jclass cls, jlong ctx_h, jlong tensor_h) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  tt_tensor* t = (tt_tensor*)(intptr_t)tensor_h;
  int64_t n = tt_tensor_numel(t);
  float* host = (float*)malloc((size_t)n * sizeof(float));
  if (!host) {
    throw_runtime(env, "allocation failed");
    return NULL;
  }
  tt_status st = tt_tensor_copy_to_host(ctx, t, host, (size_t)n);
  if (st != TT_STATUS_OK) {
    free(host);
    throw_runtime(env, tt_last_error(ctx));
    return NULL;
  }
  jfloatArray out = (*env)->NewFloatArray(env, (jsize)n);
  (*env)->SetFloatArrayRegion(env, out, 0, (jsize)n, host);
  free(host);
  return out;
}

#define JNI_BIN_OP(NAME, FN) \
  JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_##NAME(JNIEnv* env, jclass cls, jlong ctx_h, jlong a_h, jlong b_h) { \
    (void)cls; \
    tt_context* ctx = (tt_context*)(intptr_t)ctx_h; \
    tt_tensor* out = NULL; \
    tt_status st = FN(ctx, (tt_tensor*)(intptr_t)a_h, (tt_tensor*)(intptr_t)b_h, &out); \
    return create_tensor(env, st, ctx, out); \
  }

JNI_BIN_OP(add, tt_add)
JNI_BIN_OP(sub, tt_sub)
JNI_BIN_OP(mul, tt_mul)
JNI_BIN_OP(div, tt_div)
JNI_BIN_OP(matmul, tt_matmul)

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_addScalar(JNIEnv* env, jclass cls, jlong ctx_h, jlong a_h, jfloat v) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  tt_tensor* out = NULL;
  tt_status st = tt_add_scalar(ctx, (tt_tensor*)(intptr_t)a_h, v, &out);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jlong JNICALL Java_com_tinytensor_Native_mulScalar(JNIEnv* env, jclass cls, jlong ctx_h, jlong a_h, jfloat v) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  tt_tensor* out = NULL;
  tt_status st = tt_mul_scalar(ctx, (tt_tensor*)(intptr_t)a_h, v, &out);
  return create_tensor(env, st, ctx, out);
}

JNIEXPORT jfloat JNICALL Java_com_tinytensor_Native_sum(JNIEnv* env, jclass cls, jlong ctx_h, jlong a_h) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  float v = 0.0f;
  tt_status st = tt_sum(ctx, (tt_tensor*)(intptr_t)a_h, &v);
  if (st != TT_STATUS_OK) {
    throw_runtime(env, tt_last_error(ctx));
    return 0.0f;
  }
  return v;
}

JNIEXPORT jfloat JNICALL Java_com_tinytensor_Native_mean(JNIEnv* env, jclass cls, jlong ctx_h, jlong a_h) {
  (void)cls;
  tt_context* ctx = (tt_context*)(intptr_t)ctx_h;
  float v = 0.0f;
  tt_status st = tt_mean(ctx, (tt_tensor*)(intptr_t)a_h, &v);
  if (st != TT_STATUS_OK) {
    throw_runtime(env, tt_last_error(ctx));
    return 0.0f;
  }
  return v;
}
