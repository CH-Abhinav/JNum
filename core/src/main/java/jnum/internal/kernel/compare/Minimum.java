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
package jnum.internal.kernel.compare;

import static jnum.internal.Constants.*;

import jnum.NDArray;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.DoubleVector;
import jnum.internal.layout.NDIter;

import java.lang.foreign.ValueLayout;

public final class Minimum {

    private Minimum() {
        throw new AssertionError();
    }

    public static NDArray minimumFloat(NDArray a,NDArray b,NDArray resArray){
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopBound = SPECIES_F32.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_F32) {
                var vA = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vB = FloatVector.fromMemorySegment(SPECIES_F32, b.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                float valB = b.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, Math.min(valA, valB));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while (iterA.hasNext) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterA.offset);
                float valB = b.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, iterRes.offset, Math.min(valA, valB));
                
                iterA.next(); iterB.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumFloat(NDArray a,float b,NDArray resArray){
        var vB = FloatVector.broadcast(SPECIES_F32, b);

        if(a.isContiguous() && resArray.isContiguous()){
            long i = 0;
            long loopBound = SPECIES_F32.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_F32) {
                var vA = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), i * BYTES_F32, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_F32, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, i, Math.min(valA, b));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while(iterA.hasNext){
                float valA = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, iterRes.offset, Math.min(valA, b));
                
                iterA.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumDouble(NDArray a,NDArray b,NDArray resArray){
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopBound = SPECIES_F64.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_F64) {
                var vA = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vB = DoubleVector.fromMemorySegment(SPECIES_F64, b.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                double valB = b.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.min(valA, valB));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while (iterA.hasNext) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterA.offset);
                double valB = b.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, iterRes.offset, Math.min(valA, valB));

                iterA.next(); iterB.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumDouble(NDArray a,double b,NDArray resArray){
        var vB = DoubleVector.broadcast(SPECIES_F64, b);

        if(a.isContiguous() && resArray.isContiguous()){
            long i = 0;
            long loopBound = SPECIES_F64.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_F64) {
                var vA = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_F64, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, i, Math.min(valA, b));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while(iterA.hasNext){
                double valA = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, iterRes.offset, Math.min(valA, b));
                
                iterA.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumInt(NDArray a,NDArray b,NDArray resArray){
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopBound = SPECIES_I32.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_I32) {
                var vA = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vB = IntVector.fromMemorySegment(SPECIES_I32, b.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                int valB = b.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, i, Math.min(valA, valB));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while (iterA.hasNext) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, iterA.offset);
                int valB = b.getData().getAtIndex(ValueLayout.JAVA_INT, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, iterRes.offset, Math.min(valA, valB));

                iterA.next(); iterB.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumInt(NDArray a,int b,NDArray resArray){
        var vB = IntVector.broadcast(SPECIES_I32, b);

        if(a.isContiguous() && resArray.isContiguous()){
            long i = 0;
            long loopBound = SPECIES_I32.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_I32) {
                var vA = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_I32, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, i, Math.min(valA, b));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while(iterA.hasNext){
                int valA = a.getData().getAtIndex(ValueLayout.JAVA_INT, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, iterRes.offset, Math.min(valA, b));
                
                iterA.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumLong(NDArray a,NDArray b,NDArray resArray){
        if (a.isContiguous() && b.isContiguous() && resArray.isContiguous()) {
            long i = 0;
            long loopBound = SPECIES_I64.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_I64) {
                var vA = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vB = LongVector.fromMemorySegment(SPECIES_I64, b.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                long valB = b.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, i, Math.min(valA, valB));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterB = new NDIter(resArray.internalShapeUnsafe(), b.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while (iterA.hasNext) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
                long valB = b.getData().getAtIndex(ValueLayout.JAVA_LONG, iterB.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, iterRes.offset, Math.min(valA, valB));

                iterA.next(); iterB.next(); iterRes.next();
            }
        }
        return resArray;
    }

    public static NDArray minimumLong(NDArray a,long b,NDArray resArray){
        var vB = LongVector.broadcast(SPECIES_I64, b);

        if(a.isContiguous() && resArray.isContiguous()){
            long i = 0;
            long loopBound = SPECIES_I64.loopBound(a.getSize());
            
            for (; i < loopBound; i += VL_I64) {
                var vA = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
                var vRes = vA.min(vB);
                vRes.intoMemorySegment(resArray.getData(), i * BYTES_I64, NATIVE_ORDER);
            }

            for (; i < a.getSize(); i++) {
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, i, Math.min(valA, b));
            }
        } else {
            var iterA = new NDIter(resArray.internalShapeUnsafe(), a.internalStridesUnsafe());
            var iterRes = new NDIter(resArray.internalShapeUnsafe(), resArray.internalStridesUnsafe());

            while(iterA.hasNext){
                long valA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, iterRes.offset, Math.min(valA, b));
                
                iterA.next(); iterRes.next();
            }
        }
        return resArray;
    }
}
