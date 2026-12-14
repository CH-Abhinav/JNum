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
package jnum.internal.kernel.reduce;

import java.lang.foreign.ValueLayout;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

/** Scalar i64 sum, minimum, and maximum reductions. */
public final class LongReduction {

    private LongReduction() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    public static long sum(NDArray array) {
        long total = 0;
        NDIter iter = new NDIter(array.internalShapeUnsafe(), array.internalStridesUnsafe());
        while (iter.hasNext) {
            total += array.getData().getAtIndex(ValueLayout.JAVA_LONG, iter.offset);
            iter.next();
        }
        return total;
    }

    public static long max(NDArray array) {
        long value = Long.MIN_VALUE;
        NDIter iter = new NDIter(array.internalShapeUnsafe(), array.internalStridesUnsafe());
        while (iter.hasNext) {
            value = Math.max(value, array.getData().getAtIndex(ValueLayout.JAVA_LONG, iter.offset));
            iter.next();
        }
        return value;
    }

    public static long min(NDArray array) {
        long value = Long.MAX_VALUE;
        NDIter iter = new NDIter(array.internalShapeUnsafe(), array.internalStridesUnsafe());
        while (iter.hasNext) {
            value = Math.min(value, array.getData().getAtIndex(ValueLayout.JAVA_LONG, iter.offset));
            iter.next();
        }
        return value;
    }

    public static NDArray sumAxis(NDArray array, int axis, NDArray result) {
        return reduceAxis(array, axis, result, Operation.SUM);
    }

    public static NDArray maxAxis(NDArray array, int axis, NDArray result) {
        return reduceAxis(array, axis, result, Operation.MAX);
    }

    public static NDArray minAxis(NDArray array, int axis, NDArray result) {
        return reduceAxis(array, axis, result, Operation.MIN);
    }

    private static NDArray reduceAxis(NDArray array, int axis, NDArray result, Operation operation) {
        long reduceSize = array.internalShapeUnsafe()[axis];
        long reduceStride = array.internalStridesUnsafe()[axis];
        long[] resultShape = result.internalShapeUnsafe();
        long[] resultStrides = result.internalStridesUnsafe();
        long[] inputStrides = array.internalStridesUnsafe();

        for (long out = 0; out < result.getSize(); out++) {
            long remaining = out;
            long inputBase = 0;
            long outputOffset = 0;
            for (int d = resultShape.length - 1; d >= 0; d--) {
                long coordinate = remaining % resultShape[d];
                remaining /= resultShape[d];
                outputOffset += coordinate * resultStrides[d];
                int inputDimension = d >= axis ? d + 1 : d;
                inputBase += coordinate * inputStrides[inputDimension];
            }

            long accumulator = switch (operation) {
                case SUM -> 0L;
                case MAX -> Long.MIN_VALUE;
                case MIN -> Long.MAX_VALUE;
            };
            for (long k = 0; k < reduceSize; k++) {
                long value = array.getData().getAtIndex(ValueLayout.JAVA_LONG, inputBase + k * reduceStride);
                accumulator = switch (operation) {
                    case SUM -> accumulator + value;
                    case MAX -> Math.max(accumulator, value);
                    case MIN -> Math.min(accumulator, value);
                };
            }
            result.getData().setAtIndex(ValueLayout.JAVA_LONG, outputOffset, accumulator);
        }
        return result;
    }

    private enum Operation {
        SUM,
        MAX,
        MIN
    }
}
