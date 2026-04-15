# Bindings

All bindings use `include/tinytensor.h` and `tt_*` symbols.

## Python (ctypes)

- Path: `bindings/python/`
- Entry: `bindings/python/tensor.py`
- API:
  - `Tensor.zeros/ones/full/rand`
  - `add/sub/mul/div`
  - `add_scalar/mul_scalar`
  - `sum/mean`
  - `matmul`
  - `to("cpu"/"cuda")`
  - `shape`, `device`, `tolist()`, `numpy()`, `from_numpy()`

## Node.js (N-API addon)

- Path: `bindings/node/`
- Native addon: `bindings/node/src/addon.cpp`
- Build: `npm install && npm run build`
- API:
  - `Tensor.zeros/ones/full/rand`
  - `add/sub/mul/div`
  - `addScalar/mulScalar`
  - `sum/mean`
  - `matmul`
  - `to(Device.CPU|Device.CUDA)`
  - `shape`, `device`, `toArray()`

## Java (JNI + Gradle)

- Path: `bindings/java/`
- JNI bridge: `bindings/java/tinytensor_jni.c`
- Java wrapper package: `com.tinytensor`
- API:
  - `Tensor.zeros/ones/full/rand`
  - `add/sub/mul/div`
  - `addScalar/mulScalar`
  - `sum/mean`
  - `matmul`
  - `to(Device)`
  - `shape/ndim/device/toFloatArray`
  - `AutoCloseable` lifecycle
