package com.tinytensor.examples;

import com.tinytensor.Device;
import com.tinytensor.Tensor;
import com.tinytensor.TensorContext;

public class ExampleCpuGpu {
    public static void main(String[] args) {
        try (TensorContext ctx = new TensorContext();
             Tensor a = Tensor.rand(ctx, new long[]{1024, 1024}, Device.CPU, 11);
             Tensor b = Tensor.rand(ctx, new long[]{1024, 1024}, Device.CPU, 13);
             Tensor c = a.add(b)) {
            System.out.println("cpu mean=" + c.mean());
            try (Tensor g = c.to(Device.CUDA);
                 Tensor d = g.mulScalar(2.0f);
                 Tensor back = d.to(Device.CPU)) {
                System.out.println("gpu->cpu mean=" + back.mean());
            } catch (RuntimeException e) {
                System.out.println("CUDA unavailable: " + e.getMessage());
            }
        }
    }
}
