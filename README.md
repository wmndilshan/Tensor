# TinyTensor Runtime

TinyTensor is a small, modular tensor runtime focused on inference-style workloads with CPU and CUDA backends.

## Overview

- Float32-first n-dimensional tensors (`max ndim = 8`)
- CPU and CUDA storage + transfer
- Stable C ABI (`tt_*`) for binding integration
- Language bindings: Python (ctypes), Node.js (N-API), Java (JNI)
- Benchmark suite for elementwise, matmul, transfer, and end-to-end workloads

## Features

- Core tensor ops: create/destroy, zeros/ones/full/rand, clone, reshape, to-device
- Math ops: add/sub/mul/div, scalar add/mul, sum/mean, transpose2d, matmul
- Runtime dispatch and validation for shape/device/dtype
- Error handling with status codes + last-error string
- Optional AVX2 example kernel

## Architecture (text diagram)

```text
Python / Node / Java bindings
            |
            v
       include/tinytensor.h
       src/tinytensor_api.c      (stable C ABI)
            |
            v
 internal tensor runtime (tensor_t / dispatch / kernels)
   - src/tensor_core.c
   - src/ops_dispatch.c
   - src/cpu_kernels.c
   - cuda/cuda_kernels.cu
            |
            v
       CPU and CUDA memory
```

## Project Layout

```text
include/tinytensor.h
include/tensor/...
internal/
src/
cuda/
bindings/python/
bindings/node/
bindings/java/
bench/
examples/c/
examples/python/
examples/node/
examples/java/
docs/
```

## Build Instructions

### CPU-only build

```bash
cmake -S . -B build -DENABLE_CUDA=OFF
cmake --build build -j
```

### CPU + CUDA build

```bash
cmake -S . -B build -DENABLE_CUDA=ON -DTINYTENSOR_CUDA_ARCH=50
cmake --build build -j
```

### Useful options

- `-DENABLE_CUDA=ON|OFF`
- `-DENABLE_BENCHMARKS=ON|OFF`
- `-DENABLE_PYTHON_BINDINGS=ON|OFF`
- `-DENABLE_NODE_BINDINGS=ON|OFF`
- `-DENABLE_JAVA_BINDINGS=ON|OFF`
- `-DENABLE_AVX2=ON|OFF`
- `-DTINYTENSOR_CUDA_ARCH=50` (default, old GPUs)

When CUDA/JNI are missing, build falls back gracefully with warnings.

## C/C++ Usage

Run C examples:

```bash
./build/example_c_add
./build/example_c_matmul
./build/example_c_transfer
```

## Python Usage

```bash
export TENSOR_LIB_PATH=/home/nuwan/Tensor/build/libtinytensor_cpu.so
PYTHONPATH=/home/nuwan/Tensor python3 examples/python/example_add.py
python3 examples/python/example_matmul.py
python3 examples/python/example_benchmark.py
```

Python API:
- `Tensor.zeros/ones/full/rand`
- `add/sub/mul/div`
- `add_scalar/mul_scalar`
- `sum/mean`
- `matmul`
- `to("cpu"/"cuda")`
- `shape`, `device`, `tolist()`, `numpy()`, `from_numpy()`

## Node.js Usage

```bash
cd bindings/node
npm install
npm run build:cpu
export LD_LIBRARY_PATH=/home/nuwan/Tensor/build:$LD_LIBRARY_PATH
node ../../examples/node/example_add.js
node ../../examples/node/example_matmul.js
node ../../examples/node/example_cpu_gpu.js
node bench.js
```

For CUDA-backed Node addon:

```bash
npm run build:cuda
```

Node API:
- `Tensor.zeros/ones/full/rand`
- `add/sub/mul/div`
- `addScalar/mulScalar`
- `sum/mean`
- `matmul`
- `to(Device.CPU|Device.CUDA)`
- `shape`, `device`, `toArray()`

## Java Usage

```bash
cd bindings/java
./gradlew build
```

Build JNI bridge (via CMake if JNI found):

```bash
cmake -S . -B build -DENABLE_JAVA_BINDINGS=ON
cmake --build build -j
```

Run Java examples:

```bash
export LD_LIBRARY_PATH=/home/nuwan/Tensor/build:$LD_LIBRARY_PATH
cd bindings/java
./gradlew run -PmainClass=com.tinytensor.examples.ExampleAdd
./gradlew run -PmainClass=com.tinytensor.examples.ExampleMatmul
./gradlew run -PmainClass=com.tinytensor.examples.ExampleCpuGpu
./gradlew run -PmainClass=com.tinytensor.examples.ExampleBenchmark
```

## Benchmark Instructions

```bash
./build/bench_elementwise
./build/bench_matmul
./build/bench_transfer
./build/bench_all
```

## Sample Output (snippet)

```text
=== Elementwise ===
| Case | CPU avg (ms) | GPU kernel (ms) | GPU total (ms) | Kernel speedup | E2E speedup |
| add 10000000 | 31.240 | 0.620 | 6.770 | 50.39x | 4.61x |
```

## Limitations

- Dtype support currently focuses on float32
- Non-contiguous layout operations are limited
- CUDA transpose2d is not yet implemented
- Node addon currently links CPU library by default; CUDA path depends on core library selection

## Future Work

- Better CUDA reductions and tiled matmul kernels
- Broadcast semantics
- Expanded dtype coverage
- CI matrix for bindings and benchmark reporting
