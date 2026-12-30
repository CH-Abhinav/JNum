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

import static jnum.internal.Constants.*;

import java.lang.foreign.ValueLayout;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

/** Product reduction kernels for full tensors and one axis. */
public final class Prod {

    private Prod() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    public static float prodFloat(NDArray a) {
        if (a.getSize() == 0) return 1f;
        if (!a.isContiguous()) {
            float result = 1f;
            NDIter iter = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
            while (iter.hasNext) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iter.offset);
                iter.next();
            }
            return result;
        }
        long i = 0;
        long loopBound = SPECIES_F32.loopBound(a.getSize());
        var product = FloatVector.broadcast(SPECIES_F32, 1f);
        for (; i < loopBound; i += VL_F32) {
            var values = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
            product = product.mul(values);
        }
        float result = product.reduceLanes(VectorOperators.MUL);
        for (; i < a.getSize(); i++) result *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
        if (!Float.isFinite(result) || result == 0f) {
            result = 1f;
            for (long index = 0; index < a.getSize(); index++) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, index);
            }
        }
        return result;
    }

    public static double prodDouble(NDArray a) {
        if (a.getSize() == 0) return 1.0;
        if (!a.isContiguous()) {
            double result = 1.0;
            NDIter iter = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
            while (iter.hasNext) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iter.offset);
                iter.next();
            }
            return result;
        }
        long i = 0;
        long loopBound = SPECIES_F64.loopBound(a.getSize());
        var product = DoubleVector.broadcast(SPECIES_F64, 1.0);
        for (; i < loopBound; i += VL_F64) {
            var values = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            product = product.mul(values);
        }
        double result = product.reduceLanes(VectorOperators.MUL);
        for (; i < a.getSize(); i++) result *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
        if (!Double.isFinite(result) || result == 0.0) {
            result = 1.0;
            for (long index = 0; index < a.getSize(); index++) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, index);
            }
        }
        return result;
    }

    public static int prodInt(NDArray a) {
        if (a.getSize() == 0) return 1;
        if (!a.isContiguous()) {
            int result = 1;
            NDIter iter = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
            while (iter.hasNext) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_INT, iter.offset);
                iter.next();
            }
            return result;
        }
        long i = 0;
        long loopBound = SPECIES_I32.loopBound(a.getSize());
        var product = IntVector.broadcast(SPECIES_I32, 1);
        for (; i < loopBound; i += VL_I32) {
            var values = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
            product = product.mul(values);
        }
        int result = product.reduceLanes(VectorOperators.MUL);
        for (; i < a.getSize(); i++) result *= a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
        return result;
    }

    public static long prodLong(NDArray a) {
        if (a.getSize() == 0) return 1L;
        if (!a.isContiguous()) {
            long result = 1L;
            NDIter iter = new NDIter(a.internalShapeUnsafe(), a.internalStridesUnsafe());
            while (iter.hasNext) {
                result *= a.getData().getAtIndex(ValueLayout.JAVA_LONG, iter.offset);
                iter.next();
            }
            return result;
        }
        long i = 0;
        long loopBound = SPECIES_I64.loopBound(a.getSize());
        var product = LongVector.broadcast(SPECIES_I64, 1L);
        for (; i < loopBound; i += VL_I64) {
            var values = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
            product = product.mul(values);
        }
        long result = product.reduceLanes(VectorOperators.MUL);
        for (; i < a.getSize(); i++) result *= a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
        return result;
    }

    public static NDArray prodFloatAxis(NDArray a, int axis, NDArray result) {
        long axisSize = a.internalShapeUnsafe()[axis];
        long axisStride = a.internalStridesUnsafe()[axis];
        for (long out = 0; out < result.getSize(); out++) {
            long base = baseOffset(a, result, out, axis);
            float product = 1f;
            if (axisStride == 1) {
                long k = 0;
                long loopBound = SPECIES_F32.loopBound(axisSize);
                var vectorProduct = FloatVector.broadcast(SPECIES_F32, 1f);
                for (; k < loopBound; k += VL_F32) {
                    var values = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(),
                        (base + k) * BYTES_F32, NATIVE_ORDER);
                    vectorProduct = vectorProduct.mul(values);
                }
                product = vectorProduct.reduceLanes(VectorOperators.MUL);
                for (; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, base + k);
                }
            } else {
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, base + k * axisStride);
                }
            }
            if (axisStride == 1 && (!Float.isFinite(product) || product == 0f)) {
                product = 1f;
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, base + k * axisStride);
                }
            }
            result.getData().setAtIndex(ValueLayout.JAVA_FLOAT, out, product);
        }
        return result;
    }

    public static NDArray prodDoubleAxis(NDArray a, int axis, NDArray result) {
        long axisSize = a.internalShapeUnsafe()[axis];
        long axisStride = a.internalStridesUnsafe()[axis];
        for (long out = 0; out < result.getSize(); out++) {
            long base = baseOffset(a, result, out, axis);
            double product = 1.0;
            if (axisStride == 1) {
                long k = 0;
                long loopBound = SPECIES_F64.loopBound(axisSize);
                var vectorProduct = DoubleVector.broadcast(SPECIES_F64, 1.0);
                for (; k < loopBound; k += VL_F64) {
                    var values = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(),
                        (base + k) * BYTES_F64, NATIVE_ORDER);
                    vectorProduct = vectorProduct.mul(values);
                }
                product = vectorProduct.reduceLanes(VectorOperators.MUL);
                for (; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, base + k);
                }
            } else {
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, base + k * axisStride);
                }
            }
            if (axisStride == 1 && (!Double.isFinite(product) || product == 0.0)) {
                product = 1.0;
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, base + k * axisStride);
                }
            }
            result.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, out, product);
        }
        return result;
    }

    public static NDArray prodIntAxis(NDArray a, int axis, NDArray result) {
        long axisSize = a.internalShapeUnsafe()[axis];
        long axisStride = a.internalStridesUnsafe()[axis];
        for (long out = 0; out < result.getSize(); out++) {
            long base = baseOffset(a, result, out, axis);
            int product = 1;
            if (axisStride == 1) {
                long k = 0;
                long loopBound = SPECIES_I32.loopBound(axisSize);
                var vectorProduct = IntVector.broadcast(SPECIES_I32, 1);
                for (; k < loopBound; k += VL_I32) {
                    var values = IntVector.fromMemorySegment(SPECIES_I32, a.getData(),
                        (base + k) * BYTES_I32, NATIVE_ORDER);
                    vectorProduct = vectorProduct.mul(values);
                }
                product = vectorProduct.reduceLanes(VectorOperators.MUL);
                for (; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_INT, base + k);
                }
            } else {
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_INT, base + k * axisStride);
                }
            }
            result.getData().setAtIndex(ValueLayout.JAVA_INT, out, product);
        }
        return result;
    }

    public static NDArray prodLongAxis(NDArray a, int axis, NDArray result) {
        long axisSize = a.internalShapeUnsafe()[axis];
        long axisStride = a.internalStridesUnsafe()[axis];
        for (long out = 0; out < result.getSize(); out++) {
            long base = baseOffset(a, result, out, axis);
            long product = 1L;
            if (axisStride == 1) {
                long k = 0;
                long loopBound = SPECIES_I64.loopBound(axisSize);
                var vectorProduct = LongVector.broadcast(SPECIES_I64, 1L);
                for (; k < loopBound; k += VL_I64) {
                    var values = LongVector.fromMemorySegment(SPECIES_I64, a.getData(),
                        (base + k) * BYTES_I64, NATIVE_ORDER);
                    vectorProduct = vectorProduct.mul(values);
                }
                product = vectorProduct.reduceLanes(VectorOperators.MUL);
                for (; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_LONG, base + k);
                }
            } else {
                for (long k = 0; k < axisSize; k++) {
                    product *= a.getData().getAtIndex(ValueLayout.JAVA_LONG, base + k * axisStride);
                }
            }
            result.getData().setAtIndex(ValueLayout.JAVA_LONG, out, product);
        }
        return result;
    }

    private static long baseOffset(NDArray a, NDArray result, long linear, int axis) {
        long base = 0;
        long[] resultShape = result.internalShapeUnsafe();
        long[] inputStrides = a.internalStridesUnsafe();
        for (int d = resultShape.length - 1; d >= 0; d--) {
            long coordinate = linear % resultShape[d];
            linear /= resultShape[d];
            int inputDimension = d >= axis ? d + 1 : d;
            base += coordinate * inputStrides[inputDimension];
        }
        return base;
    }
}
