package com.tinytensor;

final class Native {
    static {
        System.loadLibrary("tinytensor_jni");
    }

    static native long contextCreate();
    static native void contextDestroy(long ctx);
    static native String lastError(long ctx);

    static native long tensorZeros(long ctx, long[] shape, int device);
    static native long tensorOnes(long ctx, long[] shape, int device);
    static native long tensorFull(long ctx, long[] shape, float value, int device);
    static native long tensorRand(long ctx, long[] shape, int device, long seed);
    static native void tensorDestroy(long tensor);
    static native long tensorTo(long ctx, long tensor, int device);

    static native int ndim(long tensor);
    static native long[] shape(long tensor);
    static native int device(long tensor);
    static native long numel(long tensor);
    static native float[] toFloatArray(long ctx, long tensor);

    static native long add(long ctx, long a, long b);
    static native long sub(long ctx, long a, long b);
    static native long mul(long ctx, long a, long b);
    static native long div(long ctx, long a, long b);
    static native long addScalar(long ctx, long a, float value);
    static native long mulScalar(long ctx, long a, float value);
    static native float sum(long ctx, long a);
    static native float mean(long ctx, long a);
    static native long matmul(long ctx, long a, long b);
}
