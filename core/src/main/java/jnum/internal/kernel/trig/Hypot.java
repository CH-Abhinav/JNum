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

/** Element-wise hypotenuse for contiguous inputs without explicitly squaring either operand. */
public final class Hypot {
    private Hypot() {
        throw new AssertionError();
    }

    public static NDArray hypotFloat(NDArray a, NDArray b, NDArray res) {
        long size = a.getSize();
        var aData = a.getData();
        var bData = b.getData();
        var output = res.getData();
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            long offset1 = i * BYTES_F32;
            long offset2 = (i + VL_F32) * BYTES_F32;
            var a1 = FloatVector.fromMemorySegment(SPECIES_F32, aData, offset1, NATIVE_ORDER);
            var b1 = FloatVector.fromMemorySegment(SPECIES_F32, bData, offset1, NATIVE_ORDER);
            var a2 = FloatVector.fromMemorySegment(SPECIES_F32, aData, offset2, NATIVE_ORDER);
            var b2 = FloatVector.fromMemorySegment(SPECIES_F32, bData, offset2, NATIVE_ORDER);
            var r1 = a1.lanewise(VectorOperators.HYPOT, b1);
            var r2 = a2.lanewise(VectorOperators.HYPOT, b2);
            r1.intoMemorySegment(output, offset1, NATIVE_ORDER);
            r2.intoMemorySegment(output, offset2, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            long offset = i * BYTES_F32;
            var vA = FloatVector.fromMemorySegment(SPECIES_F32, aData, offset, NATIVE_ORDER);
            var vB = FloatVector.fromMemorySegment(SPECIES_F32, bData, offset, NATIVE_ORDER);
            var r = vA.lanewise(VectorOperators.HYPOT, vB);
            r.intoMemorySegment(output, offset, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float aValue = aData.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            float bValue = bData.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            output.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.hypot(aValue, bValue));
        }
        return res;
    }

    public static NDArray hypotDouble(NDArray a, NDArray b, NDArray res) {
        long size = a.getSize();
        var aData = a.getData();
        var bData = b.getData();
        var output = res.getData();
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            long offset1 = i * BYTES_F64;
            long offset2 = (i + VL_F64) * BYTES_F64;
            var a1 = DoubleVector.fromMemorySegment(SPECIES_F64, aData, offset1, NATIVE_ORDER);
            var b1 = DoubleVector.fromMemorySegment(SPECIES_F64, bData, offset1, NATIVE_ORDER);
            var a2 = DoubleVector.fromMemorySegment(SPECIES_F64, aData, offset2, NATIVE_ORDER);
            var b2 = DoubleVector.fromMemorySegment(SPECIES_F64, bData, offset2, NATIVE_ORDER);
            var r1 = a1.lanewise(VectorOperators.HYPOT, b1);
            var r2 = a2.lanewise(VectorOperators.HYPOT, b2);
            r1.intoMemorySegment(output, offset1, NATIVE_ORDER);
            r2.intoMemorySegment(output, offset2, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            long offset = i * BYTES_F64;
            var vA = DoubleVector.fromMemorySegment(SPECIES_F64, aData, offset, NATIVE_ORDER);
            var vB = DoubleVector.fromMemorySegment(SPECIES_F64, bData, offset, NATIVE_ORDER);
            var r = vA.lanewise(VectorOperators.HYPOT, vB);
            r.intoMemorySegment(output, offset, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double aValue = aData.getAtIndex(ValueLayout.JAVA_DOUBLE, i);
            double bValue = bData.getAtIndex(ValueLayout.JAVA_DOUBLE, i);
            output.setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.hypot(aValue, bValue));
        }
        return res;
    }

    public static NDArray hypotInt(NDArray a, NDArray b, NDArray res) {
        long size = a.getSize();
        var aData = a.getData();
        var bData = b.getData();
        var output = res.getData();
        var species = SPECIES_F32.withLanes(int.class);
        long i = 0;
        long bound = size - size % (VL_F32 * 2);
        for (; i < bound; i += VL_F32 * 2) {
            long offset1 = i * BYTES_F32;
            long offset2 = (i + VL_F32) * BYTES_F32;
            var a1 = IntVector.fromMemorySegment(species, aData, offset1, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var b1 = IntVector.fromMemorySegment(species, bData, offset1, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var a2 = IntVector.fromMemorySegment(species, aData, offset2, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var b2 = IntVector.fromMemorySegment(species, bData, offset2, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var r1 = a1.lanewise(VectorOperators.HYPOT, b1);
            var r2 = a2.lanewise(VectorOperators.HYPOT, b2);
            r1.intoMemorySegment(output, offset1, NATIVE_ORDER);
            r2.intoMemorySegment(output, offset2, NATIVE_ORDER);
        }

        bound = SPECIES_F32.loopBound(size);
        for (; i < bound; i += VL_F32) {
            long offset = i * BYTES_F32;
            var vA = IntVector.fromMemorySegment(species, aData, offset, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var vB = IntVector.fromMemorySegment(species, bData, offset, NATIVE_ORDER)
                    .convert(VectorOperators.I2F, 0);
            var r = vA.lanewise(VectorOperators.HYPOT, vB);
            r.intoMemorySegment(output, offset, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            float aValue = aData.getAtIndex(ValueLayout.JAVA_INT, i);
            float bValue = bData.getAtIndex(ValueLayout.JAVA_INT, i);
            output.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.hypot(aValue, bValue));
        }
        return res;
    }

    public static NDArray hypotLong(NDArray a, NDArray b, NDArray res) {
        long size = a.getSize();
        var aData = a.getData();
        var bData = b.getData();
        var output = res.getData();
        var species = SPECIES_F64.withLanes(long.class);
        long i = 0;
        long bound = size - size % (VL_F64 * 2);
        for (; i < bound; i += VL_F64 * 2) {
            long offset1 = i * BYTES_F64;
            long offset2 = (i + VL_F64) * BYTES_F64;
            var a1 = LongVector.fromMemorySegment(species, aData, offset1, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var b1 = LongVector.fromMemorySegment(species, bData, offset1, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var a2 = LongVector.fromMemorySegment(species, aData, offset2, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var b2 = LongVector.fromMemorySegment(species, bData, offset2, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var r1 = a1.lanewise(VectorOperators.HYPOT, b1);
            var r2 = a2.lanewise(VectorOperators.HYPOT, b2);
            r1.intoMemorySegment(output, offset1, NATIVE_ORDER);
            r2.intoMemorySegment(output, offset2, NATIVE_ORDER);
        }

        bound = SPECIES_F64.loopBound(size);
        for (; i < bound; i += VL_F64) {
            long offset = i * BYTES_F64;
            var vA = LongVector.fromMemorySegment(species, aData, offset, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var vB = LongVector.fromMemorySegment(species, bData, offset, NATIVE_ORDER)
                    .convert(VectorOperators.L2D, 0);
            var r = vA.lanewise(VectorOperators.HYPOT, vB);
            r.intoMemorySegment(output, offset, NATIVE_ORDER);
        }

        for (; i < size; i++) {
            double aValue = aData.getAtIndex(ValueLayout.JAVA_LONG, i);
            double bValue = bData.getAtIndex(ValueLayout.JAVA_LONG, i);
            output.setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.hypot(aValue, bValue));
        }
        return res;
    }
}
