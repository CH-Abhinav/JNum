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
package jnum.internal.ops;

import java.lang.foreign.ValueLayout;

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.internal.kernel.reduce.*;
import jnum.internal.layout.ShapeUtil;
import jnum.internal.layout.TypeUtil;

/**
 * High-level orchestration facade for reduction operations (sum, min, max).
 *
 * <p>Supports both full-tensor reductions collapsing to scalar {@code double} values and
 * axis-specific reductions producing collapsed multidimensional {@link NDArray} outputs.</p>
 */
public final class ReduceOps {

    private ReduceOps() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    // =========================================================================
    // Reductions (Full Tensor & Axis-Specific)
    // =========================================================================

    /** Computes maximum element across the entire tensor. */
    public static double max(NDArray a) {
        return switch (a.getDType()) {
            case f32 -> Max.maxFloat(a);
            case f64 -> Max.maxDouble(a);
            case i32 -> Max.maxInt(a);
            case i64 -> Max.maxLong(a);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static long maxLong(NDArray a) {
        requireI64(a);
        return Max.maxLong(a);
    }

    public static double min(NDArray a) {
        return switch (a.getDType()) {
            case f32 -> Min.minFloat(a);
            case f64 -> Min.minDouble(a);
            case i32 -> Min.minInt(a);
            case i64 -> Min.minLong(a);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static long minLong(NDArray a) {
        requireI64(a);
        return Min.minLong(a);
    }

    public static double sum(NDArray a) {
        return switch (a.getDType()) {
            case f32 -> Sum.sumFloat(a);
            case f64 -> Sum.sumDouble(a);
            case i32 -> Sum.sumInt(a);
            case i64 -> Sum.sumLong(a);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static long sumLong(NDArray a) {
        requireI64(a);
        return Sum.sumLong(a);
    }

    private static void requireI64(NDArray array) {
        if (array.getDType() != DType.i64) {
            throw new IllegalArgumentException("Expected dtype i64 but was " + array.getDType());
        }
    }

    public static NDArray sum(NDArray a, int axis) {
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), axis);
        NDArray resArray = JNum.zeros(a.getDType(), reducedShape);
        return switch (a.getDType()) {
            case f32 -> Sum.sumFloatAxis(a, axis, resArray);
            case f64 -> Sum.sumDoubleAxis(a, axis, resArray);
            case i32 -> Sum.sumIntAxis(a, axis, resArray);
            case i64 -> Sum.sumLongAxis(a, axis, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static NDArray max(NDArray a, int axis) {
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), axis);
        NDArray resArray = JNum.zeros(a.getDType(), reducedShape);
        return switch (a.getDType()) {
            case f32 -> Max.maxFloatAxis(a, axis, resArray);
            case f64 -> Max.maxDoubleAxis(a, axis, resArray);
            case i32 -> Max.maxIntAxis(a, axis, resArray);
            case i64 -> Max.maxLongAxis(a, axis, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static NDArray min(NDArray a, int axis) {
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), axis);
        NDArray resArray = JNum.zeros(a.getDType(), reducedShape);
        return switch (a.getDType()) {
            case f32 -> Min.minFloatAxis(a, axis, resArray);
            case f64 -> Min.minDoubleAxis(a, axis, resArray);
            case i32 -> Min.minIntAxis(a, axis, resArray);
            case i64 -> Min.minLongAxis(a, axis, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static NDArray prod(NDArray a) {
        validateReductionLayout(a);
        requireProductDType(a);
        NDArray result = JNum.zeros(a.getDType());
        switch (a.getDType()) {
            case f32 -> result.getData().setAtIndex(ValueLayout.JAVA_FLOAT, 0, Prod.prodFloat(a));
            case f64 -> result.getData().setAtIndex(ValueLayout.JAVA_DOUBLE, 0, Prod.prodDouble(a));
            case i32 -> result.getData().setAtIndex(ValueLayout.JAVA_INT, 0, Prod.prodInt(a));
            case i64 -> result.getData().setAtIndex(ValueLayout.JAVA_LONG, 0, Prod.prodLong(a));
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        }
        return result;
    }

    public static NDArray prod(NDArray a, int axis) {
        validateReductionLayout(a);
        requireProductDType(a);
        int normalizedAxis = normalizeAxis(a, axis);
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), normalizedAxis);
        NDArray result = JNum.zeros(a.getDType(), reducedShape);
        return switch (a.getDType()) {
            case f32 -> Prod.prodFloatAxis(a, normalizedAxis, result);
            case f64 -> Prod.prodDoubleAxis(a, normalizedAxis, result);
            case i32 -> Prod.prodIntAxis(a, normalizedAxis, result);
            case i64 -> Prod.prodLongAxis(a, normalizedAxis, result);
            default -> throw new UnsupportedOperationException("This dtype " + a.getDType() + " doesn't support this method");
        };
    }

    public static NDArray argmax(NDArray a) {
        validateReductionLayout(a);
        NDArray result = JNum.zeros(DType.i64);
        result.getData().setAtIndex(ValueLayout.JAVA_LONG, 0, ArgMax.argmax(a));
        return result;
    }

    public static NDArray argmax(NDArray a, int axis) {
        validateReductionLayout(a);
        int normalizedAxis = normalizeAxis(a, axis);
        requireNonEmptyAxis(a, normalizedAxis, "argmax");
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), normalizedAxis);
        return ArgMax.argmaxAxis(a, normalizedAxis, JNum.zeros(DType.i64, reducedShape));
    }

    public static NDArray argmin(NDArray a) {
        validateReductionLayout(a);
        NDArray result = JNum.zeros(DType.i64);
        result.getData().setAtIndex(ValueLayout.JAVA_LONG, 0, ArgMin.argmin(a));
        return result;
    }

    public static NDArray argmin(NDArray a, int axis) {
        validateReductionLayout(a);
        int normalizedAxis = normalizeAxis(a, axis);
        requireNonEmptyAxis(a, normalizedAxis, "argmin");
        long[] reducedShape = ShapeUtil.calculateReductionShape(a.internalShapeUnsafe(), normalizedAxis);
        return ArgMin.argminAxis(a, normalizedAxis, JNum.zeros(DType.i64, reducedShape));
    }

    private static int normalizeAxis(NDArray a, int axis) {
        int normalizedAxis = axis < 0 ? axis + a.dim() : axis;
        if (normalizedAxis < 0 || normalizedAxis >= a.dim()) {
            throw new IllegalArgumentException("Axis " + axis + " is out of bounds for shape " + a.shapeString());
        }
        return normalizedAxis;
    }

    private static void requireNonEmptyAxis(NDArray a, int axis, String operation) {
        if (a.internalShapeUnsafe()[axis] == 0) {
            throw new IllegalArgumentException(operation + " cannot reduce an empty axis");
        }
    }

    private static void requireProductDType(NDArray a) {
        if (a.getDType() == DType.bool) {
            throw new UnsupportedOperationException("Product reduction does not support dtype bool");
        }
    }

    private static void validateReductionLayout(NDArray a) {
        if (a.getSize() == 0) return;
        long[] shape = a.internalShapeUnsafe();
        long[] strides = a.internalStridesUnsafe();
        for (int axis = 0; axis < shape.length; axis++) {
            if (shape[axis] > 1 && strides[axis] < 0) {
                throw new IllegalArgumentException("Negative strides are not supported.");
            }
        }
    }

    public static double dot(NDArray a, NDArray b) {
        if (a.dim() != 1 || b.dim() != 1) {
            throw new IllegalArgumentException("Dot product requires 1D vectors. Shapes: " + a.shapeString() + ", " + b.shapeString());
        }
        if (a.getSize() != b.getSize()) {
            throw new IllegalArgumentException("Vector sizes must match for dot product.");
        }
        DType targetType = TypeUtil.promoteTypes(a.getDType(), b.getDType());
        NDArray A = a.cast(targetType);
        NDArray B = b.cast(targetType);
        if (!A.isContiguous()) {
            A = A.contiguous();
        }
        if (!B.isContiguous()) {
            B = B.contiguous();
        }
        return switch (targetType) {
            case f32 -> Dot.dotFloat(A, B);
            case i32 -> Dot.dotInt(A, B);
            case i64 -> Dot.dotLong(A, B);
            case f64 -> Dot.dotDouble(A, B);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    // =========================================================================
    // Low-Level Kernel Forwarders
    // =========================================================================

    public static double sumFloat(NDArray a){
        return Sum.sumFloat(a);
    }

    public static double sumInt(NDArray a){
        return Sum.sumInt(a);
    }

    public static double sumDouble(NDArray a){
        return Sum.sumDouble(a);
    }

    public static NDArray sumFloatAxis(NDArray a,int axis,NDArray resArray){
        return Sum.sumFloatAxis(a, axis, resArray);
    }

    public static NDArray sumIntAxis(NDArray a,int axis,NDArray resArray){
        return Sum.sumIntAxis(a, axis, resArray);
    }

    public static NDArray sumDoubleAxis(NDArray a,int axis,NDArray resArray){
        return Sum.sumDoubleAxis(a, axis, resArray);
    }

    public static double maxFloat(NDArray a){
        return Max.maxFloat(a);
    }

    public static NDArray maxFloatAxis(NDArray a,int axis,NDArray resArray){
        return Max.maxFloatAxis(a, axis, resArray);
    }

    public static double maxInt(NDArray a) {
        return Max.maxInt(a);
    }

    public static NDArray maxIntAxis(NDArray a,int axis,NDArray resArray){
        return Max.maxIntAxis(a, axis, resArray);
    }

    public static double maxDouble(NDArray a) {
        return Max.maxDouble(a);
    }

    public static NDArray maxDoubleAxis(NDArray a,int axis,NDArray resArray){
        return Max.maxDoubleAxis(a, axis, resArray);
    }

    public static double minFloat(NDArray a){
        return Min.minFloat(a);
    }

    public static NDArray minFloatAxis(NDArray a,int axis,NDArray resArray){
        return Min.minFloatAxis(a, axis, resArray);
    }

    public static double minInt(NDArray a) {
        return Min.minInt(a);
    }

    public static NDArray minIntAxis(NDArray a,int axis,NDArray resArray){
        return Min.minIntAxis(a, axis, resArray);
    }

    public static double minDouble(NDArray a) {
        return Min.minDouble(a);
    }

    public static NDArray minDoubleAxis(NDArray a,int axis,NDArray resArray){
        return Min.minDoubleAxis(a, axis, resArray);
    }

    public static double dotFloat(NDArray a,NDArray b){
        return Dot.dotFloat(a, b);
    }

    public static double dotInt(NDArray a,NDArray b){
        return Dot.dotInt(a, b);
    }

    public static double dotDouble(NDArray a,NDArray b){
        return Dot.dotDouble(a, b);
    }
}
