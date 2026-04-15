package com.tinytensor;

import java.util.Arrays;

public final class Tensor implements AutoCloseable {
    private final TensorContext context;
    private long handle;

    private Tensor(TensorContext context, long handle) {
        this.context = context;
        this.handle = handle;
    }

    public static Tensor zeros(TensorContext ctx, long[] shape, Device device) {
        return new Tensor(ctx, Native.tensorZeros(ctx.handle(), shape, device.code()));
    }

    public static Tensor ones(TensorContext ctx, long[] shape, Device device) {
        return new Tensor(ctx, Native.tensorOnes(ctx.handle(), shape, device.code()));
    }

    public static Tensor full(TensorContext ctx, long[] shape, float value, Device device) {
        return new Tensor(ctx, Native.tensorFull(ctx.handle(), shape, value, device.code()));
    }

    public static Tensor rand(TensorContext ctx, long[] shape, Device device, long seed) {
        return new Tensor(ctx, Native.tensorRand(ctx.handle(), shape, device.code(), seed));
    }

    private long requireHandle() {
        if (handle == 0) throw new IllegalStateException("Tensor closed");
        return handle;
    }

    public Tensor add(Tensor other) { return new Tensor(context, Native.add(context.handle(), requireHandle(), other.requireHandle())); }
    public Tensor sub(Tensor other) { return new Tensor(context, Native.sub(context.handle(), requireHandle(), other.requireHandle())); }
    public Tensor mul(Tensor other) { return new Tensor(context, Native.mul(context.handle(), requireHandle(), other.requireHandle())); }
    public Tensor div(Tensor other) { return new Tensor(context, Native.div(context.handle(), requireHandle(), other.requireHandle())); }
    public Tensor addScalar(float v) { return new Tensor(context, Native.addScalar(context.handle(), requireHandle(), v)); }
    public Tensor mulScalar(float v) { return new Tensor(context, Native.mulScalar(context.handle(), requireHandle(), v)); }
    public float sum() { return Native.sum(context.handle(), requireHandle()); }
    public float mean() { return Native.mean(context.handle(), requireHandle()); }
    public Tensor matmul(Tensor other) { return new Tensor(context, Native.matmul(context.handle(), requireHandle(), other.requireHandle())); }
    public Tensor to(Device device) { return new Tensor(context, Native.tensorTo(context.handle(), requireHandle(), device.code())); }

    public long[] shape() { return Native.shape(requireHandle()); }
    public int ndim() { return Native.ndim(requireHandle()); }
    public Device device() { return Device.fromCode(Native.device(requireHandle())); }
    public float[] toFloatArray() { return Native.toFloatArray(context.handle(), requireHandle()); }

    public String shapeString() {
        return Arrays.toString(shape());
    }

    @Override
    public void close() {
        if (handle != 0) {
            Native.tensorDestroy(handle);
            handle = 0;
        }
    }

    @Override
    protected void finalize() throws Throwable {
        close();
        super.finalize();
    }
}
