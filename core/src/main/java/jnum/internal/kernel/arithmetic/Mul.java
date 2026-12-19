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
package jnum.internal.kernel.arithmetic;

import static jnum.internal.Constants.*;

import java.lang.foreign.ValueLayout;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.DoubleVector;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

/**
 * Hardware SIMD element-wise multiplication kernel for float, double, int, and long data types.
 *
 * <p>Optimized for HotSpot C2 with:
 * <ul>
 *   <li>Contiguous 2-way unrolling ({@code VL * 2}) to maximize register utilization and hide memory latency.</li>
 *   <li>Vector species main loop followed by a scalar cleanup loop for tail elements.</li>
 *   <li>Strided fallback via {@link NDIter} coordinate traversal for non-contiguous views.</li>
 * </ul>
 * </p>
 */
public final class Mul {

    private Mul() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    /** Multiplies float arrays with SIMD acceleration. */
    public static NDArray mulFloat(NDArray a, NDArray b, NDArray resArray) {
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_F32 * 2));
                         
            for (; i < loopbound; i += VL_F32 * 2) {
                var vA1 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vA2 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
                var vB1 = FloatVector.fromMemorySegment(SPECIES_F32, b.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vB2 = FloatVector.fromMemorySegment(SPECIES_F32, b.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
                                 
                var VRes1 = vA1.mul(vB1);
                var VRes2 = vA2.mul(vB2);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            }
            loopbound = SPECIES_F32.loopBound(a.getSize());
            for (; i < loopbound; i += VL_F32) {
                var vA = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vB = FloatVector.fromMemorySegment(SPECIES_F32, b.getData(), i * BYTES_F32, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                float valB = b.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)(valA * valB));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterA.offset);
                float valB = b.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, iterRes.offset, (float)(valA * valB));
                iterA.next();
                iterB.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulFloat(NDArray a, float b, NDArray resArray) {
        var vB = FloatVector.broadcast(SPECIES_F32, b);
                 
        if (a.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_F32 * 2));
                         
            for (; i < loopbound; i += VL_F32 * 2) {
                var vA1 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vA2 = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
                var VRes1 = vA1.mul(vB);
                var VRes2 = vA2.mul(vB);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_F32) * BYTES_F32, NATIVE_ORDER);
            }
            loopbound = SPECIES_F32.loopBound(a.getSize());
            for (; i < loopbound; i += VL_F32) {
                var vA = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)(valA * b));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, iterRes.offset, (float)(valA * b));
                iterA.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulDouble(NDArray a, NDArray b, NDArray resArray) {
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_F64 * 2));
                         
            for (; i < loopbound; i += VL_F64 * 2) {
                var vA1 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vA2 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
                var vB1 = DoubleVector.fromMemorySegment(SPECIES_F64, b.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vB2 = DoubleVector.fromMemorySegment(SPECIES_F64, b.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
                                 
                var VRes1 = vA1.mul(vB1);
                var VRes2 = vA2.mul(vB2);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            }
            loopbound = SPECIES_F64.loopBound(a.getSize());
            for (; i < loopbound; i += VL_F64) {
                var vA = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vB = DoubleVector.fromMemorySegment(SPECIES_F64, b.getData(), i * BYTES_F64, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                double valB = b.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, (double)(valA * valB));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterA.offset);
                double valB = b.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, iterRes.offset, (double)(valA * valB));
                iterA.next();
                iterB.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulDouble(NDArray a, double b, NDArray resArray) {
        var vB = DoubleVector.broadcast(SPECIES_F64, b);
                 
        if (a.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_F64 * 2));
                         
            for (; i < loopbound; i += VL_F64 * 2) {
                var vA1 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vA2 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
                var VRes1 = vA1.mul(vB);
                var VRes2 = vA2.mul(vB);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_F64) * BYTES_F64, NATIVE_ORDER);
            }
            loopbound = SPECIES_F64.loopBound(a.getSize());
            for (; i < loopbound; i += VL_F64) {
                var vA = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, (double)(valA * b));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, iterRes.offset, (double)(valA * b));
                iterA.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulInt(NDArray a, NDArray b, NDArray resArray) {
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_I32 * 2));
                         
            for (; i < loopbound; i += VL_I32 * 2) {
                var vA1 = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vA2 = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), (i + VL_I32) * BYTES_I32, NATIVE_ORDER);
                var vB1 = IntVector.fromMemorySegment(SPECIES_I32, b.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vB2 = IntVector.fromMemorySegment(SPECIES_I32, b.getData(), (i + VL_I32) * BYTES_I32, NATIVE_ORDER);
                                 
                var VRes1 = vA1.mul(vB1);
                var VRes2 = vA2.mul(vB2);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_I32) * BYTES_I32, NATIVE_ORDER);
            }
            loopbound = SPECIES_I32.loopBound(a.getSize());
            for (; i < loopbound; i += VL_I32) {
                var vA = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vB = IntVector.fromMemorySegment(SPECIES_I32, b.getData(), i * BYTES_I32, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                int valB = b.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, i, (int)(valA * valB));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, iterA.offset);
                int valB = b.getData().getAtIndex(ValueLayout.JAVA_INT, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, iterRes.offset, (int)(valA * valB));
                iterA.next();
                iterB.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulInt(NDArray a, int b, NDArray resArray) {
        var vB = IntVector.broadcast(SPECIES_I32, b);
                 
        if (a.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_I32 * 2));
                         
            for (; i < loopbound; i += VL_I32 * 2) {
                var vA1 = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vA2 = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), (i + VL_I32) * BYTES_I32, NATIVE_ORDER);
                var VRes1 = vA1.mul(vB);
                var VRes2 = vA2.mul(vB);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_I32) * BYTES_I32, NATIVE_ORDER);
            }
            loopbound = SPECIES_I32.loopBound(a.getSize());
            for (; i < loopbound; i += VL_I32) {
                var vA = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, i, (int)(valA * b));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, iterRes.offset, (int)(valA * b));
                iterA.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulLong(NDArray a, NDArray b, NDArray resArray) {
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_I64 * 2));
                         
            for (; i < loopbound; i += VL_I64 * 2) {
                var vA1 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vA2 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
                var vB1 = LongVector.fromMemorySegment(SPECIES_I64, b.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vB2 = LongVector.fromMemorySegment(SPECIES_I64, b.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
                                 
                var VRes1 = vA1.mul(vB1);
                var VRes2 = vA2.mul(vB2);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
            }
            loopbound = SPECIES_I64.loopBound(a.getSize());
            for (; i < loopbound; i += VL_I64) {
                var vA = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vB = LongVector.fromMemorySegment(SPECIES_I64, b.getData(), i * BYTES_I64, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                long valB = b.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, i, (long)(valA * valB));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
                long valB = b.getData().getAtIndex(ValueLayout.JAVA_LONG, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, iterRes.offset, (long)(valA * valB));
                iterA.next();
                iterB.next();
                iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray mulLong(NDArray a, long b, NDArray resArray) {
        var vB = LongVector.broadcast(SPECIES_I64, b);
                 
        if (a.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopbound = a.getSize() - (a.getSize() % (VL_I64 * 2));
                         
            for (; i < loopbound; i += VL_I64 * 2) {
                var vA1 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vA2 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
                var VRes1 = vA1.mul(vB);
                var VRes2 = vA2.mul(vB);
                                 
                VRes1.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
                VRes2.intoMemorySegment(resArray.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
            }
            loopbound = SPECIES_I64.loopBound(a.getSize());
            for (; i < loopbound; i += VL_I64) {
                var vA = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var VRes = vA.mul(vB);
                VRes.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
            }
            for (; i < a.getSize(); i++) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, i, (long)(valA * b));
            }
        } else {
            NDIter iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            NDIter iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());
            while (iterA.hasNext) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, iterRes.offset, (long)(valA * b));
                iterA.next();
                iterRes.next();
            }
        }
        return resArray;
    }


}
