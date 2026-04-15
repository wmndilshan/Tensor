package com.tinytensor.examples;

import com.tinytensor.Device;
import com.tinytensor.Tensor;
import com.tinytensor.TensorContext;

public class ExampleAdd {
    public static void main(String[] args) {
        try (TensorContext ctx = new TensorContext();
             Tensor a = Tensor.rand(ctx, new long[]{2, 3}, Device.CPU, 1);
             Tensor b = Tensor.ones(ctx, new long[]{2, 3}, Device.CPU);
             Tensor c = a.add(b).mulScalar(2.0f)) {
            System.out.println("shape=" + c.shapeString() + " mean=" + c.mean());
        }
    }
}
