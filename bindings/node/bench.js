'use strict';
const { Tensor, Device } = require('./index');

function bench(name, fn, iters = 5, warmup = 1) {
  for (let i = 0; i < warmup; i++) fn();
  const samples = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    fn();
    samples.push(performance.now() - t0);
  }
  const avg = samples.reduce((a, b) => a + b, 0) / samples.length;
  console.log(`${name}: avg=${avg.toFixed(3)}ms min=${Math.min(...samples).toFixed(3)} max=${Math.max(...samples).toFixed(3)}`);
}

const a = Tensor.rand([1_000_000], Device.CPU, 1);
const b = Tensor.rand([1_000_000], Device.CPU, 2);
bench('cpu add 1M', () => a.add(b));

try {
  const ag = a.to(Device.CUDA);
  const bg = b.to(Device.CUDA);
  bench('gpu add 1M total', () => ag.add(bg).to(Device.CPU));
} catch (e) {
  console.log('CUDA benchmark unavailable:', e.message);
}
