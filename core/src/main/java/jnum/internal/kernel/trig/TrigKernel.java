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

import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

import static java.lang.foreign.ValueLayout.*;

/** Scalar traversal for non-contiguous trigonometric inputs and outputs. */
public final class TrigKernel {
    private TrigKernel() {
        throw new AssertionError();
    }

    /** TrigOps validates the output and snapshots overlapping inputs before traversal. */
    public static NDArray strided(NDArray a, NDArray out, DoubleUnaryOperator op) {
        NDIter input = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
        NDIter output = new NDIter(out.internalShapeUnsafe(), out.internalStridesUnsafe());
        for (long i = 0; i < out.getSize(); i++) {
            double value = read(a, input.offset);
            write(out, output.offset, op.applyAsDouble(value));
            input.next();
            output.next();
        }
        return out;
    }

    /** Broadcast axes have zero stride. Each input and the output advance independently. */
    public static NDArray strided(NDArray a, NDArray b, NDArray out, DoubleBinaryOperator op) {
        NDIter left = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
        NDIter right = new NDIter(b.internalShapeUnsafe(), b.internalStridesUnsafe());
        NDIter output = new NDIter(out.internalShapeUnsafe(), out.internalStridesUnsafe());
        for (long i = 0; i < out.getSize(); i++) {
            double value = op.applyAsDouble(read(a, left.offset), read(b, right.offset));
            write(out, output.offset, value);
            left.next();
            right.next();
            output.next();
        }
        return out;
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
        switch (out.getDType()) {
            case f32 -> out.getData().setAtIndex(JAVA_FLOAT, index, (float) value);
            case f64 -> out.getData().setAtIndex(JAVA_DOUBLE, index, value);
            default -> throw new UnsupportedOperationException("Expected a floating-point output.");
        }
    }
}
