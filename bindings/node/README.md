# Node.js Binding

This binding uses a native N-API addon (`bindings/node/src/addon.cpp`) over the stable `tt_*` C ABI.

## Build

```bash
cd bindings/node
npm install
npm run build:cpu
```

Ensure the core library is discoverable:

```bash
export LD_LIBRARY_PATH=/home/nuwan/Tensor/build:$LD_LIBRARY_PATH
```

## API

```js
const { Tensor, Device } = require('./bindings/node');
const a = Tensor.rand([1024, 1024], Device.CPU, 1);
const b = Tensor.ones([1024, 1024], Device.CPU);
const c = a.add(b);
console.log(c.mean());
```

### Supported methods
- Static: `zeros`, `ones`, `full`, `rand`
- Instance: `add`, `sub`, `mul`, `div`, `addScalar`, `mulScalar`, `sum`, `mean`, `matmul`, `to`, `toArray`
- Accessors: `shape`, `device`

## Examples

```bash
node ../../examples/node/example_add.js
node ../../examples/node/example_matmul.js
node ../../examples/node/example_cpu_gpu.js
node bench.js
```

CUDA addon build:

```bash
npm run build:cuda
```
