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

/** Shared scalar traversal for first-index argmin and argmax reductions. */
final class ArgReduce {

    private ArgReduce() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    static long global(NDArray a, boolean maximum, String operation) {
        if (a.getSize() == 0) {
            throw new IllegalArgumentException(operation + " cannot reduce an empty array");
        }

        NDIter iter = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
        long bestOffset = iter.offset;
        long bestIndex = 0;
        if (isNaN(a, bestOffset)) return bestIndex;
        long index = 1;
        iter.next();
        while (iter.hasNext) {
            long candidateOffset = iter.offset;
            if (isNaN(a, candidateOffset)) return index;
            if (isBetter(a, candidateOffset, bestOffset, maximum)) {
                bestOffset = candidateOffset;
                bestIndex = index;
            }
            index++;
            iter.next();
        }
        return bestIndex;
    }

    static NDArray axis(NDArray a, int axis, NDArray result, boolean maximum, String operation) {
        long axisSize = a.internalShapeUnsafe()[axis];
        if (axisSize == 0) {
            throw new IllegalArgumentException(operation + " cannot reduce an empty axis");
        }

        long[] resultShape = result.internalShapeUnsafe();
        long[] inputStrides = a.internalStridesUnsafe();
        long axisStride = inputStrides[axis];
        for (long out = 0; out < result.getSize(); out++) {
            long linear = out;
            long base = 0;
            for (int d = resultShape.length - 1; d >= 0; d--) {
                long coordinate = linear % resultShape[d];
                linear /= resultShape[d];
                int inputDimension = d >= axis ? d + 1 : d;
                base += coordinate * inputStrides[inputDimension];
            }

            long bestIndex = 0;
            long bestOffset = base;
            if (isNaN(a, bestOffset)) {
                result.getData().setAtIndex(ValueLayout.JAVA_LONG, out, bestIndex);
                continue;
            }
            for (long k = 1; k < axisSize; k++) {
                long candidateOffset = base + k * axisStride;
                if (isNaN(a, candidateOffset)) {
                    bestIndex = k;
                    break;
                }
                if (isBetter(a, candidateOffset, bestOffset, maximum)) {
                    bestOffset = candidateOffset;
                    bestIndex = k;
                }
            }
            result.getData().setAtIndex(ValueLayout.JAVA_LONG, out, bestIndex);
        }
        return result;
    }

    private static boolean isBetter(NDArray a, long candidate, long current, boolean maximum) {
        int comparison = compare(a, candidate, current);
        return maximum ? comparison > 0 : comparison < 0;
    }

    private static boolean isNaN(NDArray a, long offset) {
        return switch (a.getDType()) {
            case f32 -> Float.isNaN(a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, offset));
            case f64 -> Double.isNaN(a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, offset));
            default -> false;
        };
    }

    private static int compare(NDArray a, long candidate, long current) {
        return switch (a.getDType()) {
            case f32 -> compareFloats(a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, candidate),
                a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, current));
            case f64 -> compareDoubles(a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, candidate),
                a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, current));
            case i32 -> Integer.compare(a.getData().getAtIndex(ValueLayout.JAVA_INT, candidate),
                a.getData().getAtIndex(ValueLayout.JAVA_INT, current));
            case i64 -> Long.compare(a.getData().getAtIndex(ValueLayout.JAVA_LONG, candidate),
                a.getData().getAtIndex(ValueLayout.JAVA_LONG, current));
            case bool -> Byte.compare(a.getData().getAtIndex(ValueLayout.JAVA_BYTE, candidate),
                a.getData().getAtIndex(ValueLayout.JAVA_BYTE, current));
        };
    }

    private static int compareFloats(float candidate, float current) {
        if (candidate > current) return 1;
        if (candidate < current) return -1;
        return 0;
    }

    private static int compareDoubles(double candidate, double current) {
        if (candidate > current) return 1;
        if (candidate < current) return -1;
        return 0;
    }
}
