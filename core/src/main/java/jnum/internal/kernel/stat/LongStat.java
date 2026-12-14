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
package jnum.internal.kernel.stat;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.math.BigInteger;
import java.util.Arrays;

import jnum.JNum;
import jnum.NDArray;
import jnum.internal.layout.NDIter;
import jnum.internal.layout.ShapeUtil;

public final class LongStat {

    private LongStat() {
        throw new AssertionError("LongStat kernel cannot be instantiated.");
    }

    public static NDArray cumsumFlat(NDArray a, NDArray res) {
        NDIter iter = new NDIter(a.internalShapeUnsafe());
        MemorySegment source = a.getData();
        MemorySegment target = res.getData();
        long offset = 0;
        long sum = 0;
        while (iter.hasNext) {
            long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
            sum += source.get(ValueLayout.JAVA_LONG, byteOffset);
            target.setAtIndex(ValueLayout.JAVA_LONG, offset++, sum);
            iter.next();
        }
        return res;
    }

    public static NDArray cumsumAxis(NDArray a, int axis, NDArray res) {
        NDArray source = a.isContiguous() ? a : a.copy();
        long total = a.getSize();
        if (total == 0) return res;
        MemorySegment.copy(source.getData(), 0, res.getData(), 0, total * Long.BYTES);

        long[] shape = a.internalShapeUnsafe();
        long axisLen = shape[axis];
        long innerLen = 1;
        for (int d = axis + 1; d < shape.length; d++) innerLen *= shape[d];
        long outerLen = total / (axisLen * innerLen);
        MemorySegment target = res.getData();
        for (long outer = 0; outer < outerLen; outer++) {
            long base = outer * axisLen * innerLen;
            for (long k = 1; k < axisLen; k++) {
                long previous = base + (k - 1) * innerLen;
                long current = base + k * innerLen;
                for (long inner = 0; inner < innerLen; inner++) {
                    long value = target.getAtIndex(ValueLayout.JAVA_LONG, current + inner)
                            + target.getAtIndex(ValueLayout.JAVA_LONG, previous + inner);
                    target.setAtIndex(ValueLayout.JAVA_LONG, current + inner, value);
                }
            }
        }
        return res;
    }

    public static NDArray cumprodFlat(NDArray a, NDArray res) {
        NDIter iter = new NDIter(a.internalShapeUnsafe());
        MemorySegment source = a.getData();
        MemorySegment target = res.getData();
        long offset = 0;
        long product = 1;
        while (iter.hasNext) {
            long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
            product *= source.get(ValueLayout.JAVA_LONG, byteOffset);
            target.setAtIndex(ValueLayout.JAVA_LONG, offset++, product);
            iter.next();
        }
        return res;
    }

    public static NDArray cumprodAxis(NDArray a, int axis, NDArray res) {
        NDArray source = a.isContiguous() ? a : a.copy();
        long total = a.getSize();
        if (total == 0) return res;
        MemorySegment.copy(source.getData(), 0, res.getData(), 0, total * Long.BYTES);

        long[] shape = a.internalShapeUnsafe();
        long axisLen = shape[axis];
        long innerLen = 1;
        for (int d = axis + 1; d < shape.length; d++) innerLen *= shape[d];
        long outerLen = total / (axisLen * innerLen);
        MemorySegment target = res.getData();
        for (long outer = 0; outer < outerLen; outer++) {
            long base = outer * axisLen * innerLen;
            for (long k = 1; k < axisLen; k++) {
                long previous = base + (k - 1) * innerLen;
                long current = base + k * innerLen;
                for (long inner = 0; inner < innerLen; inner++) {
                    long value = target.getAtIndex(ValueLayout.JAVA_LONG, current + inner)
                            * target.getAtIndex(ValueLayout.JAVA_LONG, previous + inner);
                    target.setAtIndex(ValueLayout.JAVA_LONG, current + inner, value);
                }
            }
        }
        return res;
    }

    public static long mode(NDArray a) {
        int size = Math.toIntExact(a.getSize());
        if (size == 0) throw new IllegalArgumentException("Mode is undefined for an empty array.");
        long[] values = new long[size];
        NDIter iter = new NDIter(a.internalShapeUnsafe());
        int i = 0;
        while (iter.hasNext) {
            long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
            values[i++] = a.getData().get(ValueLayout.JAVA_LONG, byteOffset);
            iter.next();
        }
        Arrays.sort(values);
        return findMode(values);
    }

    public static NDArray modeAxis(NDArray a, int axis, NDArray res) {
        int axisSize = Math.toIntExact(a.internalShapeUnsafe()[axis]);
        if (axisSize == 0 && res.getSize() > 0) {
            throw new IllegalArgumentException("Mode is undefined for an empty reduction axis.");
        }
        long axisStride = a.internalStridesUnsafe()[axis];
        long[] values = new long[axisSize];
        long resultSize = res.getSize();
        MemorySegment source = a.getData();
        MemorySegment target = res.getData();

        for (long i = 0; i < resultSize; i++) {
            long tempIndex = i;
            long baseOffset = 0;
            long resultOffset = 0;
            for (int d = res.dim() - 1; d >= 0; d--) {
                long coordinate = tempIndex % res.internalShapeUnsafe()[d];
                tempIndex /= res.internalShapeUnsafe()[d];
                resultOffset += coordinate * res.internalStridesUnsafe()[d];
                int inputDim = d >= axis ? d + 1 : d;
                baseOffset += coordinate * a.internalStridesUnsafe()[inputDim];
            }
            for (int k = 0; k < axisSize; k++) {
                values[k] = source.getAtIndex(ValueLayout.JAVA_LONG, baseOffset + (long) k * axisStride);
            }
            Arrays.sort(values);
            target.setAtIndex(ValueLayout.JAVA_LONG, resultOffset, findMode(values));
        }
        return res;
    }

    public static NDArray ptpAxis(NDArray a, int axis, NDArray res) {
        long axisSize = a.internalShapeUnsafe()[axis];
        long axisStride = a.internalStridesUnsafe()[axis];
        long resultSize = res.getSize();
        MemorySegment source = a.getData();
        MemorySegment target = res.getData();

        for (long i = 0; i < resultSize; i++) {
            long tempIndex = i;
            long baseOffset = 0;
            long resultOffset = 0;
            for (int d = res.dim() - 1; d >= 0; d--) {
                long coordinate = tempIndex % res.internalShapeUnsafe()[d];
                tempIndex /= res.internalShapeUnsafe()[d];
                resultOffset += coordinate * res.internalStridesUnsafe()[d];
                int inputDim = d >= axis ? d + 1 : d;
                baseOffset += coordinate * a.internalStridesUnsafe()[inputDim];
            }
            if (axisSize == 0) {
                target.setAtIndex(ValueLayout.JAVA_DOUBLE, resultOffset, Double.NaN);
                continue;
            }
            long min = source.getAtIndex(ValueLayout.JAVA_LONG, baseOffset);
            long max = min;
            for (long k = 1; k < axisSize; k++) {
                long value = source.getAtIndex(ValueLayout.JAVA_LONG, baseOffset + k * axisStride);
                if (value < min) min = value;
                if (value > max) max = value;
            }
            double range = BigInteger.valueOf(max).subtract(BigInteger.valueOf(min)).doubleValue();
            target.setAtIndex(ValueLayout.JAVA_DOUBLE, resultOffset, range);
        }
        return res;
    }

    public static NDArray diff(NDArray a, int axis, Arena arena) {
        long[] inputShape = a.internalShapeUnsafe();
        long[] outputShape = inputShape.clone();
        outputShape[axis]--;
        NDArray result = JNum.zeros(arena, a.getDType(), outputShape);
        if (result.getSize() == 0) return result;

        NDArray source = a.isContiguous() ? a : a.copy();
        long axisLen = inputShape[axis];
        long outputAxisLen = axisLen - 1;
        long innerLen = 1;
        for (int d = axis + 1; d < inputShape.length; d++) innerLen *= inputShape[d];
        long outerLen = a.getSize() / (axisLen * innerLen);
        MemorySegment sourceSegment = source.getData();
        MemorySegment resultSegment = result.getData();
        for (long outer = 0; outer < outerLen; outer++) {
            long inputBase = outer * axisLen * innerLen;
            long outputBase = outer * outputAxisLen * innerLen;
            for (long k = 0; k < outputAxisLen; k++) {
                long current = inputBase + k * innerLen;
                long next = current + innerLen;
                long output = outputBase + k * innerLen;
                for (long inner = 0; inner < innerLen; inner++) {
                    long difference = sourceSegment.getAtIndex(ValueLayout.JAVA_LONG, next + inner)
                            - sourceSegment.getAtIndex(ValueLayout.JAVA_LONG, current + inner);
                    resultSegment.setAtIndex(ValueLayout.JAVA_LONG, output + inner, difference);
                }
            }
        }
        return result;
    }

    private static long findMode(long[] values) {
        long mode = values[0];
        int maxCount = 1;
        int currentCount = 1;
        for (int i = 1; i < values.length; i++) {
            if (values[i] == values[i - 1]) {
                currentCount++;
            } else {
                if (currentCount > maxCount) {
                    mode = values[i - 1];
                    maxCount = currentCount;
                }
                currentCount = 1;
            }
        }
        if (currentCount > maxCount) mode = values[values.length - 1];
        return mode;
    }
}
