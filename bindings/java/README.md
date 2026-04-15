# Java JNI Binding

JNI bridge is implemented in `bindings/java/tinytensor_jni.c` and Java wrappers are in `com.tinytensor`.

## Build Java classes

```bash
cd bindings/java
./gradlew build
```

## Build JNI native library

Preferred via CMake:

```bash
cmake -S . -B build -DENABLE_JAVA_BINDINGS=ON
cmake --build build -j
```

Or manually (Linux):

```bash
gcc -fPIC -shared \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
  -I../../include bindings/java/tinytensor_jni.c \
  -Lbuild -ltinytensor_cpu -o build/libtinytensor_jni.so
```

## Run examples

```bash
export LD_LIBRARY_PATH=/home/nuwan/Tensor/build:$LD_LIBRARY_PATH
cd bindings/java
./gradlew run --args=''
```

Or run a specific example:

```bash
./gradlew run -PmainClass=com.tinytensor.examples.ExampleCpuGpu
```
