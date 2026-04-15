# Benchmarks

## Binaries

- `bench_elementwise`
- `bench_matmul`
- `bench_transfer`
- `bench_all` (runs all above)

## Methodology

- Warmup iterations before timing.
- Multiple measured iterations.
- Report average/min/max/stddev internally (avg shown in summary table).
- Compare:
  - CPU total
  - GPU kernel-only (CUDA events, when enabled)
  - GPU end-to-end including transfer
  - Speedup ratios

## Workloads

### Elementwise
- add, mul
- sizes: 1M, 10M, 50M, 100M float32

### Matmul
- sizes: 128, 256, 512, 1024, 2048 square matrices

### Transfer
- H2D + D2H
- sizes: 1MB, 10MB, 100MB, 500MB

## Usage

```bash
./build/bench_elementwise
./build/bench_matmul
./build/bench_transfer
./build/bench_all
```
