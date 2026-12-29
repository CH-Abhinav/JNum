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

/** Element-wise inverse hyperbolic sine for contiguous input and output. */
public final class Asinh {
    // Above 2^28 the correction to log(2|x|) is smaller than double precision.
    private static final double LARGE = 0x1.0p28;
    private static final double LN2 = Math.log(2.0);

    private Asinh() {
        throw new AssertionError();
    }

    /** Scalar fallback for tails and non-contiguous views. */
    public static double scalar(double x) {
        double a = Math.abs(x);
        if (a > LARGE) {
            return Math.copySign(Math.log(a) + LN2, x);
        }
        // Rationalize sqrt(1 + a*a) - 1 to keep small arguments accurate.
        double square = a * a;
        double correction = square / (1.0 + Math.sqrt(1.0 + square));
        return Math.copySign(Math.log1p(a + correction), x);
    }

    private static FloatVector vector(FloatVector x) {
        FloatVector a = x.abs();
        FloatVector square = a.mul(a);
        var correction = square.div(square.add(1f).sqrt().add(1f));
        var y = a.add(correction).lanewise(VectorOperators.LOG1P);
        var large = a.compare(VectorOperators.GT, (float) LARGE);
        if (large.anyTrue()) {
            y = y.blend(a.lanewise(VectorOperators.LOG).add((float) LN2), large);
        }
        return y.blend(y.neg(), x.test(VectorOperators.IS_NEGATIVE));
    }

    private static DoubleVector vector(DoubleVector x) {
        DoubleVector a = x.abs();
        DoubleVector square = a.mul(a);
        var correction = square.div(square.add(1.0).sqrt().add(1.0));
        var y = a.add(correction).lanewise(VectorOperators.LOG1P);
        var large = a.compare(VectorOperators.GT, LARGE);
        if (large.anyTrue()) {
            y = y.blend(a.lanewise(VectorOperators.LOG).add(LN2), large);
        }
        return y.blend(y.neg(), x.test(VectorOperators.IS_NEGATIVE));
    }

    public static NDArray asinhFloat(NDArray a, NDArray resArray) {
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

    public static NDArray asinhDouble(NDArray a, NDArray resArray) {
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

    public static NDArray asinhInt(NDArray a, NDArray resArray) {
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

    public static NDArray asinhLong(NDArray a, NDArray resArray) {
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
