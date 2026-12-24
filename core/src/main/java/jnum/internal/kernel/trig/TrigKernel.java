/*
 * Copyright © 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package jnum.internal.kernel.trig;

import java.util.function.DoubleUnaryOperator;
import jnum.DType;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

import static java.lang.foreign.ValueLayout.*;

/** Scalar tails and views share the same element conversions as the vector kernels. */
final class TrigKernel {
    private TrigKernel() {}

    static void strided(NDArray a, NDArray out, DoubleUnaryOperator op) {
        NDIter input = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
        NDIter output = new NDIter(out.internalShapeUnsafe(), out.internalStridesUnsafe());
        for (long i = 0; i < out.getSize(); i++) {
            write(out, output.offset, op.applyAsDouble(read(a, input.offset)));
            input.next();
            output.next();
        }
    }

    static void tail(NDArray a, NDArray out, long start, DoubleUnaryOperator op) {
        for (long i = start; i < out.getSize(); i++) {
            write(out, i, op.applyAsDouble(read(a, i)));
        }
    }

    private static double read(NDArray a, long index) {
        return switch (a.getDType()) {
            case f32 -> a.getData().getAtIndex(JAVA_FLOAT, index);
            case f64 -> a.getData().getAtIndex(JAVA_DOUBLE, index);
            case i32 -> (float) a.getData().getAtIndex(JAVA_INT, index);
            case i64 -> a.getData().getAtIndex(JAVA_LONG, index);
            default -> throw new UnsupportedOperationException("Expected a numeric tensor.");
        };
    }

    private static void write(NDArray out, long index, double value) {
        if (out.getDType() == DType.f32) out.getData().setAtIndex(JAVA_FLOAT, index, (float) value);
        else out.getData().setAtIndex(JAVA_DOUBLE, index, value);
    }
}
