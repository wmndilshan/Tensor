package com.tinytensor.examples;

import com.tinytensor.Device;
import com.tinytensor.Tensor;
import com.tinytensor.TensorContext;

public class ExampleMatmul {
    public static void main(String[] args) {
        try (TensorContext ctx = new TensorContext();
             Tensor a = Tensor.rand(ctx, new long[]{128, 128}, Device.CPU, 5);
             Tensor b = Tensor.rand(ctx, new long[]{128, 128}, Device.CPU, 7);
             Tensor c = a.matmul(b)) {
            System.out.println("matmul shape=" + c.shapeString() + " mean=" + c.mean());
        }
    }
}
