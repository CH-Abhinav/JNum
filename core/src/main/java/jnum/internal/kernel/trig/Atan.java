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

/** Element-wise arc tangent in radians for contiguous input and output. */
public final class Atan {
    private Atan() {
        throw new AssertionError();
    }

    public static NDArray atanFloat(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            var v1 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var v2 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            var r1 = v1.lanewise(VectorOperators.ATAN);
            var r2 = v2.lanewise(VectorOperators.ATAN);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            var v = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var r = v.lanewise(VectorOperators.ATAN);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float value = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.atan(value));
        }
        return resArray;
    }

    public static NDArray atanDouble(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            var v1 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var v2 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            var r1 = v1.lanewise(VectorOperators.ATAN);
            var r2 = v2.lanewise(VectorOperators.ATAN);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            var v = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var r = v.lanewise(VectorOperators.ATAN);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double value = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.atan(value));
        }
        return resArray;
    }

    public static NDArray atanInt(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            var v1 = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var v2 = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            var x1 = v1.convert(VectorOperators.I2F, 0);
            var x2 = v2.convert(VectorOperators.I2F, 0);
            var r1 = x1.lanewise(VectorOperators.ATAN);
            var r2 = x2.lanewise(VectorOperators.ATAN);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            var v = IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class), a.getData(), i * BYTES_F32, NATIVE_ORDER);
            var x = v.convert(VectorOperators.I2F, 0);
            var r = x.lanewise(VectorOperators.ATAN);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float value = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.atan(value));
        }
        return resArray;
    }

    public static NDArray atanLong(NDArray a, NDArray resArray) {
        long size = a.getSize();
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            var v1 = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var v2 = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            var x1 = v1.convert(VectorOperators.L2D, 0);
            var x2 = v2.convert(VectorOperators.L2D, 0);
            var r1 = x1.lanewise(VectorOperators.ATAN);
            var r2 = x2.lanewise(VectorOperators.ATAN);
            r1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            r2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            var v = LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class), a.getData(), i * BYTES_F64, NATIVE_ORDER);
            var x = v.convert(VectorOperators.L2D, 0);
            var r = x.lanewise(VectorOperators.ATAN);
            r.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double value = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
            resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.atan(value));
        }
        return resArray;
    }
}
