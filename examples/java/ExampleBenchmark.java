package com.tinytensor.examples;

import com.tinytensor.Device;
import com.tinytensor.Tensor;
import com.tinytensor.TensorContext;

public class ExampleBenchmark {
    public static void main(String[] args) {
        try (TensorContext ctx = new TensorContext();
             Tensor a = Tensor.rand(ctx, new long[]{1_000_000}, Device.CPU, 21);
             Tensor b = Tensor.rand(ctx, new long[]{1_000_000}, Device.CPU, 22)) {
            for (int i = 0; i < 2; i++) a.add(b).close();
            long t0 = System.nanoTime();
            for (int i = 0; i < 5; i++) a.add(b).close();
            long t1 = System.nanoTime();
            System.out.println("cpu add 1M avg ms = " + ((t1 - t0) / 1e6 / 5.0));
        }
    }
}
