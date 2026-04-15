package com.tinytensor;

public final class TensorContext implements AutoCloseable {
    private long handle;

    public TensorContext() {
        this.handle = Native.contextCreate();
        if (this.handle == 0) {
            throw new RuntimeException("Failed to create context");
        }
    }

    long handle() {
        if (handle == 0) throw new IllegalStateException("Context closed");
        return handle;
    }

    @Override
    public void close() {
        if (handle != 0) {
            Native.contextDestroy(handle);
            handle = 0;
        }
    }
}
