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

import java.lang.foreign.ValueLayout;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jnum.NDArray;

import static jnum.internal.Constants.*;

/** Element-wise inverse hyperbolic tangent for contiguous input and output. */
public final class Atanh {
    private Atanh() {
        throw new AssertionError();
    }

    /** Scalar fallback for tails and non-contiguous views. */
    public static double scalar(double x) {
        // log1p avoids cancellation near zero. At |x| = 1 the ratio is +infinity.
        double a = Math.abs(x);
        if (a > 1.0) return Double.NaN;
        return Math.copySign(0.5 * Math.log1p((a + a) / (1.0 - a)), x);
    }

    private static FloatVector vector(FloatVector x) {
        FloatVector a = x.abs();
        FloatVector ratio = a.add(a).div(a.neg().add(1f));
        FloatVector y = ratio.lanewise(VectorOperators.LOG1P).mul(0.5f);
        y = y.blend(Float.NaN, a.compare(VectorOperators.GT, 1f));
        return y.blend(y.neg(), x.test(VectorOperators.IS_NEGATIVE));
    }

    private static DoubleVector vector(DoubleVector x) {
        DoubleVector a = x.abs();
        DoubleVector ratio = a.add(a).div(a.neg().add(1.0));
        DoubleVector y = ratio.lanewise(VectorOperators.LOG1P).mul(0.5);
        y = y.blend(Double.NaN, a.compare(VectorOperators.GT, 1.0));
        return y.blend(y.neg(), x.test(VectorOperators.IS_NEGATIVE));
    }

    public static NDArray atanhFloat(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            var v1 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var v2 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            var r1 = vector(v1);
            var r2 = vector(v2);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            var v = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var r = vector(v);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float value = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) scalar(value));
        }
        return resArray;
    }

    public static NDArray atanhDouble(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            var v1 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var v2 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            var r1 = vector(v1);
            var r2 = vector(v2);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            var v = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var r = vector(v);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double value = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, scalar(value));
        }
        return resArray;
    }

    public static NDArray atanhInt(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            var v1 = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var v2 = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            var x1 = (FloatVector) v1.convert(VectorOperators.I2F, 0);
            var x2 = (FloatVector) v2.convert(VectorOperators.I2F, 0);
            var r1 = vector(x1);
            var r2 = vector(x2);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            var v = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var x = (FloatVector) v.convert(VectorOperators.I2F, 0);
            var r = vector(x);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float value = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) scalar(value));
        }
        return resArray;
    }

    public static NDArray atanhLong(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            var v1 = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var v2 = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            var x1 = (DoubleVector) v1.convert(VectorOperators.L2D, 0);
            var x2 = (DoubleVector) v2.convert(VectorOperators.L2D, 0);
            var r1 = vector(x1);
            var r2 = vector(x2);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            var v = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var x = (DoubleVector) v.convert(VectorOperators.L2D, 0);
            var r = vector(x);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double value = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, scalar(value));
        }
        return resArray;
    }
}
