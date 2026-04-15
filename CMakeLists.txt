cmake_minimum_required(VERSION 3.18)
project(tinytensor LANGUAGES C CXX)

option(ENABLE_CUDA "Build CUDA backend" ON)
option(ENABLE_AVX2 "Build optional AVX2 example" ON)
option(ENABLE_BENCHMARKS "Build benchmark binaries" ON)
option(ENABLE_PYTHON_BINDINGS "Install python sources" ON)
option(ENABLE_NODE_BINDINGS "Prepare node addon files" ON)
option(ENABLE_JAVA_BINDINGS "Prepare java JNI files" ON)
set(TINYTENSOR_CUDA_ARCH "50" CACHE STRING "CUDA SM architecture (e.g. 50, 61, 75, 86)")

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})

set(TENSOR_CORE_SRC
  src/error.c
  src/tensor_core.c
  src/tensor_memory.c
  src/cpu_kernels.c
  src/ops_dispatch.c
  src/tinytensor_api.c
)

if(ENABLE_AVX2)
  list(APPEND TENSOR_CORE_SRC src/cpu_avx2.c)
endif()

add_library(tinytensor_cpu SHARED ${TENSOR_CORE_SRC} src/cuda_stub.c)
target_include_directories(tinytensor_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(tinytensor_cpu PRIVATE TENSOR_BUILD_CPU=1)
set_target_properties(tinytensor_cpu PROPERTIES OUTPUT_NAME tinytensor_cpu)

if(ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(tinytensor_cpu PRIVATE -mavx2)
endif()

set(TINYTENSOR_MAIN_LIB tinytensor_cpu)
set(TINYTENSOR_HAS_CUDA 0)

if(ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_library(tinytensor_cuda SHARED ${TENSOR_CORE_SRC} cuda/cuda_kernels.cu)
    target_include_directories(tinytensor_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(tinytensor_cuda PRIVATE TENSOR_USE_CUDA=1)
    set_target_properties(tinytensor_cuda PROPERTIES CUDA_ARCHITECTURES "${TINYTENSOR_CUDA_ARCH}" OUTPUT_NAME tinytensor_cuda)
    set(TINYTENSOR_MAIN_LIB tinytensor_cuda)
    set(TINYTENSOR_HAS_CUDA 1)
  else()
    message(WARNING "CUDA compiler not found. Building CPU-only.")
  endif()
endif()

add_library(tinytensor ALIAS ${TINYTENSOR_MAIN_LIB})

add_executable(example_c_add examples/c/elementwise_add.c)
target_link_libraries(example_c_add PRIVATE ${TINYTENSOR_MAIN_LIB})
add_executable(example_c_matmul examples/c/matmul.c)
target_link_libraries(example_c_matmul PRIVATE ${TINYTENSOR_MAIN_LIB})
add_executable(example_c_transfer examples/c/cpu_gpu_transfer.c)
target_link_libraries(example_c_transfer PRIVATE ${TINYTENSOR_MAIN_LIB})

if(ENABLE_BENCHMARKS)
  add_executable(bench_elementwise bench/bench_elementwise.cpp)
  target_link_libraries(bench_elementwise PRIVATE ${TINYTENSOR_MAIN_LIB})
  add_executable(bench_matmul bench/bench_matmul.cpp)
  target_link_libraries(bench_matmul PRIVATE ${TINYTENSOR_MAIN_LIB})
  add_executable(bench_transfer bench/bench_transfer.cpp)
  target_link_libraries(bench_transfer PRIVATE ${TINYTENSOR_MAIN_LIB})
  add_executable(bench_all bench/bench_all.cpp)
  target_link_libraries(bench_all PRIVATE ${TINYTENSOR_MAIN_LIB})

  if(TINYTENSOR_HAS_CUDA)
    target_compile_definitions(bench_elementwise PRIVATE TENSOR_USE_CUDA=1)
    target_compile_definitions(bench_matmul PRIVATE TENSOR_USE_CUDA=1)
    target_compile_definitions(bench_transfer PRIVATE TENSOR_USE_CUDA=1)
    target_compile_definitions(bench_all PRIVATE TENSOR_USE_CUDA=1)
    target_link_libraries(bench_elementwise PRIVATE cudart)
    target_link_libraries(bench_matmul PRIVATE cudart)
    target_link_libraries(bench_transfer PRIVATE cudart)
  endif()
endif()

if(ENABLE_JAVA_BINDINGS)
  find_package(JNI)
  if(JNI_FOUND)
    add_library(tinytensor_jni SHARED bindings/java/tinytensor_jni.c)
    target_include_directories(tinytensor_jni PRIVATE ${JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(tinytensor_jni PRIVATE ${TINYTENSOR_MAIN_LIB})
    set_target_properties(tinytensor_jni PROPERTIES OUTPUT_NAME tinytensor_jni)
  else()
    message(WARNING "JNI not found. Java native bridge target disabled.")
  endif()
endif()
