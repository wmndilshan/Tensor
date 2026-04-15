# Architecture

TinyTensor is split into a stable C ABI surface (`tt_*`) and backend internals.

```text
Language Bindings (Python / Node / Java)
            |
            v
      include/tinytensor.h
      src/tinytensor_api.c      <-- stable C ABI (opaque handles)
            |
            v
   tensor/* internal API (tensor_t / ops)
   - src/tensor_core.c
   - src/ops_dispatch.c
   - src/cpu_kernels.c
   - src/tensor_memory.c
   - cuda/cuda_kernels.cu
            |
            v
     CPU memory + CUDA memory
```

## Design notes

- **Opaque handles**: `tt_tensor` and `tt_context` hide internal layout from bindings.
- **C ABI stability**: All binding-facing APIs are `extern "C"` compatible.
- **Dispatch model**: Device-aware dispatcher chooses CPU or CUDA kernels after validating shape/dtype/device.
- **Error model**: Integer status codes + thread-local last error string.
- **Data movement**: Explicit copy helpers (`tt_tensor_copy_to_host`, `tt_tensor_copy_from_host`, `tt_tensor_to_device`).
