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

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;
import jnum.NDArray;
import jnum.internal.layout.NDIter;
import jnum.internal.layout.ShapeUtil;

/**
 * SIMD maximum element reduction kernel for full-tensor and axis-specific reductions.
 *
 * <p>Employs {@code VectorOperators.MAX} to vectorize peak finding, followed by
 * horizontal vector lane reduction.</p>
 */
public final class Max {

    private Max() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    /** Finds maximum float value across the entire array. */
    public static double maxFloat(NDArray a) {
        if(!a.isContiguous()){
            float finalMax = Float.NEGATIVE_INFINITY;
            NDIter iter = new NDIter(a.internalShapeUnsafe());
            while(iter.hasNext){
                long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
                finalMax = Math.max(finalMax, a.getData().get(ValueLayout.JAVA_FLOAT, byteOffset));
                iter.next();
            }
            return (double) finalMax;
        }
        long i=0;
        long loopbound=SPECIES_F32.loopBound(a.getSize());
        var vMax = FloatVector.broadcast(SPECIES_F32, Float.NEGATIVE_INFINITY);
        for(;i<loopbound;i+=VL_F32){
            var v1=FloatVector.fromMemorySegment(SPECIES_F32, a.getData(),i*BYTES_F32,NATIVE_ORDER);
            vMax=vMax.max(v1);
        }
        float finalMax=vMax.reduceLanes(VectorOperators.MAX);
        for (; i < a.getSize(); i++) {
            float tailVal = a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, i);
            if (tailVal > finalMax) {
                finalMax = tailVal;
            }
        }
        return (double) finalMax;
    }

    public static NDArray maxFloatAxis(NDArray a,int axis,NDArray resArray){
        long size= a.internalShapeUnsafe()[axis];
        long strideA= a.internalStridesUnsafe()[axis];

        for(int i=0;i<resArray.getSize();i++){
            long tempIndex=i;
            long baseOffset=0;
            long offsetRes=0;
            for (int d = resArray.internalShapeUnsafe().length - 1; d >= 0; d--) {
                long coord = tempIndex % resArray.internalShapeUnsafe()[d];
                tempIndex /= resArray.internalShapeUnsafe()[d];
                offsetRes += coord * resArray.internalStridesUnsafe()[d];
                
                int aDim = (d >= axis) ? d + 1 : d;
                baseOffset += coord * a.internalStridesUnsafe()[aDim];
            }

            if(strideA==1){
                var vAcc = FloatVector.broadcast(SPECIES_F32, Float.NEGATIVE_INFINITY);
                long k = 0;
                long loopbound = SPECIES_F32.loopBound(size);
                for(; k<loopbound ;k += VL_F32){
                    var vVal = FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), (baseOffset + k) * 4L, NATIVE_ORDER);
                    vAcc = vAcc.max(vVal);
                }
                float acc = vAcc.reduceLanes(VectorOperators.MAX);
                for (; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, baseOffset + k));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, offsetRes, acc);
            }else{
                float acc = Float.NEGATIVE_INFINITY;
                for (long k = 0; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_FLOAT, baseOffset + k * strideA));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_FLOAT, offsetRes, acc);
            }
        }
        return resArray;
    }

    public static double maxInt(NDArray a) {
        if(!a.isContiguous()){
            int finalMax = Integer.MIN_VALUE;
            NDIter iter = new NDIter(a.internalShapeUnsafe());
            while(iter.hasNext){
                long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
                finalMax = Math.max(finalMax, a.getData().get(ValueLayout.JAVA_INT, byteOffset));
                iter.next();
            }
            return (double) finalMax;
        }
        long i = 0;
        long loopbound = SPECIES_I32.loopBound(a.getSize());
        var vMax = IntVector.broadcast(SPECIES_I32, Integer.MIN_VALUE);
        for (; i < loopbound; i += VL_I32) {
            var v1 = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), i * BYTES_I32, NATIVE_ORDER);
            vMax = vMax.max(v1);
        }
        int finalMax = vMax.reduceLanes(VectorOperators.MAX);
        for (; i < a.getSize(); i++) {
            int tailVal = a.getData().getAtIndex(ValueLayout.JAVA_INT, i);
            if (tailVal > finalMax) finalMax = tailVal;
        }
        return (double) finalMax;
    }

    public static long maxLong(NDArray a) {
        if(!a.isContiguous()){
            long finalMax = Long.MIN_VALUE;
            NDIter iter = new NDIter(a.internalShapeUnsafe());
            while(iter.hasNext){
                long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
                finalMax = Math.max(finalMax, a.getData().get(ValueLayout.JAVA_LONG, byteOffset));
                iter.next();
            }
            return finalMax;
        }
        // Two accumulators merged before reduceLanes(): AVX2 has no native 64-bit lane max, and a single
        // loop-carried accumulator measured several times slower than the scalar loop there.
        long i = 0;
        long loopbound = a.getSize() - (a.getSize() % (VL_I64 * 2));
        var vMax1 = LongVector.broadcast(SPECIES_I64, Long.MIN_VALUE);
        var vMax2 = LongVector.broadcast(SPECIES_I64, Long.MIN_VALUE);
        for (; i < loopbound; i += VL_I64 * 2) {
            var v1 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
            var v2 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (i + VL_I64) * BYTES_I64, NATIVE_ORDER);
            vMax1 = vMax1.max(v1);
            vMax2 = vMax2.max(v2);
        }
        loopbound = SPECIES_I64.loopBound(a.getSize());
        for (; i < loopbound; i += VL_I64) {
            var v1 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), i * BYTES_I64, NATIVE_ORDER);
            vMax1 = vMax1.max(v1);
        }
        long finalMax = vMax1.max(vMax2).reduceLanes(VectorOperators.MAX);
        for (; i < a.getSize(); i++) {
            long tailVal = a.getData().getAtIndex(ValueLayout.JAVA_LONG, i);
            if (tailVal > finalMax) finalMax = tailVal;
        }
        return finalMax;
    }

    public static NDArray maxIntAxis(NDArray a,int axis,NDArray resArray){
        long size= a.internalShapeUnsafe()[axis];
        long strideA= a.internalStridesUnsafe()[axis];

        for(int i=0;i<resArray.getSize();i++){
            long tempIndex=i;
            long baseOffset=0;
            long offsetRes=0;
            for (int d = resArray.internalShapeUnsafe().length - 1; d >= 0; d--) {
                long coord = tempIndex % resArray.internalShapeUnsafe()[d];
                tempIndex /= resArray.internalShapeUnsafe()[d];
                offsetRes += coord * resArray.internalStridesUnsafe()[d];
                
                int aDim = (d >= axis) ? d + 1 : d;
                baseOffset += coord * a.internalStridesUnsafe()[aDim];
            }

            if(strideA==1){
                var vAcc = IntVector.broadcast(SPECIES_I32, Integer.MIN_VALUE);
                long k = 0;
                long loopbound = SPECIES_I32.loopBound(size);
                for(; k<loopbound ;k += VL_I32){
                    var vVal = IntVector.fromMemorySegment(SPECIES_I32, a.getData(), (baseOffset + k) * 4L, NATIVE_ORDER);
                    vAcc = vAcc.max(vVal);
                }
                int acc = vAcc.reduceLanes(VectorOperators.MAX);
                for (; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_INT, baseOffset + k));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, offsetRes, acc);
            }else{
                int acc = Integer.MIN_VALUE;
                for (long k = 0; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_INT, baseOffset + k * strideA));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_INT, offsetRes, acc);
            }
        }
        return resArray;
    }

    public static NDArray maxLongAxis(NDArray a,int axis,NDArray resArray){
        long size= a.internalShapeUnsafe()[axis];
        long strideA= a.internalStridesUnsafe()[axis];

        for(int i=0;i<resArray.getSize();i++){
            long tempIndex=i;
            long baseOffset=0;
            long offsetRes=0;
            for (int d = resArray.internalShapeUnsafe().length - 1; d >= 0; d--) {
                long coord = tempIndex % resArray.internalShapeUnsafe()[d];
                tempIndex /= resArray.internalShapeUnsafe()[d];
                offsetRes += coord * resArray.internalStridesUnsafe()[d];

                int aDim = (d >= axis) ? d + 1 : d;
                baseOffset += coord * a.internalStridesUnsafe()[aDim];
            }

            if(strideA==1){
                var vAcc1 = LongVector.broadcast(SPECIES_I64, Long.MIN_VALUE);
                var vAcc2 = LongVector.broadcast(SPECIES_I64, Long.MIN_VALUE);
                long k = 0;
                long loopbound = size - (size % (VL_I64 * 2));
                for(; k<loopbound ;k += VL_I64 * 2){
                    var vVal1 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (baseOffset + k) * 8L, NATIVE_ORDER);
                    var vVal2 = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (baseOffset + k + VL_I64) * 8L, NATIVE_ORDER);
                    vAcc1 = vAcc1.max(vVal1);
                    vAcc2 = vAcc2.max(vVal2);
                }
                loopbound = SPECIES_I64.loopBound(size);
                for(; k<loopbound ;k += VL_I64){
                    var vVal = LongVector.fromMemorySegment(SPECIES_I64, a.getData(), (baseOffset + k) * 8L, NATIVE_ORDER);
                    vAcc1 = vAcc1.max(vVal);
                }
                long acc = vAcc1.max(vAcc2).reduceLanes(VectorOperators.MAX);
                for (; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_LONG, baseOffset + k));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, offsetRes, acc);
            }else{
                long acc = Long.MIN_VALUE;
                for (long k = 0; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_LONG, baseOffset + k * strideA));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_LONG, offsetRes, acc);
            }
        }
        return resArray;
    }

    public static double maxDouble(NDArray a) {
        if(!a.isContiguous()){
            double finalMax = Double.NEGATIVE_INFINITY;
            NDIter iter = new NDIter(a.internalShapeUnsafe());
            while(iter.hasNext){
                long byteOffset = ShapeUtil.getByteOffset(iter.coords, a.internalStridesUnsafe(), a.getDType());
                finalMax = Math.max(finalMax, a.getData().get(ValueLayout.JAVA_DOUBLE, byteOffset));
                iter.next();
            }
            return finalMax;
        }
        long i = 0;
        long loopbound = SPECIES_F64.loopBound(a.getSize());
        var vMax = DoubleVector.broadcast(SPECIES_F64, Double.NEGATIVE_INFINITY);
        for (; i < loopbound; i += VL_F64) {
            var v1 = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), i * BYTES_F64, NATIVE_ORDER);
            vMax = vMax.max(v1);
        }
        double finalMax = vMax.reduceLanes(VectorOperators.MAX);
        for (; i < a.getSize(); i++) {
            double tailVal = a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, i);
            if (tailVal > finalMax) finalMax = tailVal;
        }
        return (double) finalMax;
    }

    public static NDArray maxDoubleAxis(NDArray a,int axis,NDArray resArray){
        long size= a.internalShapeUnsafe()[axis];
        long strideA= a.internalStridesUnsafe()[axis];

        for(int i=0;i<resArray.getSize();i++){
            long tempIndex=i;
            long baseOffset=0;
            long offsetRes=0;
            for (int d = resArray.internalShapeUnsafe().length - 1; d >= 0; d--) {
                long coord = tempIndex % resArray.internalShapeUnsafe()[d];
                tempIndex /= resArray.internalShapeUnsafe()[d];
                offsetRes += coord * resArray.internalStridesUnsafe()[d];
                
                int aDim = (d >= axis) ? d + 1 : d;
                baseOffset += coord * a.internalStridesUnsafe()[aDim];
            }

            if(strideA==1){
                var vAcc = DoubleVector.broadcast(SPECIES_F64, Double.NEGATIVE_INFINITY);
                long k = 0;
                long loopbound = SPECIES_F64.loopBound(size);
                for(; k<loopbound ;k += VL_F64){
                    var vVal = DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), (baseOffset + k) * 8L, NATIVE_ORDER);
                    vAcc = vAcc.max(vVal);
                }
                double acc = vAcc.reduceLanes(VectorOperators.MAX);
                for (; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, baseOffset + k));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, offsetRes, acc);
            }else{
                double acc = Double.NEGATIVE_INFINITY;
                for (long k = 0; k < size; k++) {
                    acc = Math.max(acc, a.getData().getAtIndex(ValueLayout.JAVA_DOUBLE, baseOffset + k * strideA));
                }
                resArray.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, offsetRes, acc);
            }
        }
        return resArray;
    }
}
