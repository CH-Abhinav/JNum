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

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.internal.kernel.compare.*;
import jnum.internal.layout.ShapeUtil;
import jnum.internal.layout.TypeUtil;
import jnum.internal.layout.ValidUtil;

/**
 * High-level orchestration facade for element-wise comparison operations (maximum, minimum).
 *
 * <p>Handles broadcasting between shapes, operand type promotion, and dispatches to
 * type-specialized SIMD kernels in {@link jnum.internal.kernel.compare}.</p>
 */
public final class CompareOps {

    private CompareOps() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    // =========================================================================
    // Element-Wise Maximum
    // =========================================================================

    /** Element-wise maximum between two arrays with broadcasting. */
    public static NDArray maximum(NDArray a, NDArray b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), b.getDType());
        long[] targetShape = ShapeUtil.calculateBroadcastShape(a.internalShapeUnsafe(), b.internalShapeUnsafe());
        NDArray A = ValidUtil.prepareBroadcastOperand(a, targetShape, targetType);
        NDArray B = ValidUtil.prepareBroadcastOperand(b, targetShape, targetType);
        NDArray resArray = JNum.zeros(targetType, targetShape);
        return switch (targetType) {
            case f32 -> Maximum.maximumFloat(A, B, resArray);
            case i32 -> Maximum.maximumInt(A, B, resArray);
            case f64 -> Maximum.maximumDouble(A, B, resArray);
            case i64 -> LongComparison.maximum(A, B, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray maximum(NDArray a, float b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Maximum.maximumFloat(A, b, resArray);
            case i32 -> throw new UnsupportedOperationException();
            case f64 -> Maximum.maximumDouble(A, b, resArray);
            case i64 -> LongComparison.maximum(A, (long) b, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray maximum(NDArray a, int b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Maximum.maximumFloat(A, b, resArray);
            case i32 -> Maximum.maximumInt(A, b, resArray);
            case f64 -> Maximum.maximumDouble(A, b, resArray);
            case i64 -> LongComparison.maximum(A, b, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray maximum(NDArray a, double b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32, i32 -> throw new UnsupportedOperationException();
            case f64 -> Maximum.maximumDouble(A, b, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray maximum(NDArray a, long b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray result = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Maximum.maximumFloat(A, (float) b, result);
            case f64 -> Maximum.maximumDouble(A, b, result);
            case i64 -> LongComparison.maximum(A, b, result);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    // =========================================================================
    // High-Level Minimum
    // =========================================================================

    public static NDArray minimum(NDArray a, NDArray b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), b.getDType());
        long[] targetShape = ShapeUtil.calculateBroadcastShape(a.internalShapeUnsafe(), b.internalShapeUnsafe());
        NDArray A = ValidUtil.prepareBroadcastOperand(a, targetShape, targetType);
        NDArray B = ValidUtil.prepareBroadcastOperand(b, targetShape, targetType);
        NDArray resArray = JNum.zeros(targetType, targetShape);
        return switch (targetType) {
            case f32 -> Minimum.minimumFloat(A, B, resArray);
            case i32 -> Minimum.minimumInt(A, B, resArray);
            case f64 -> Minimum.minimumDouble(A, B, resArray);
            case i64 -> LongComparison.minimum(A, B, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray minimum(NDArray a, float b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Minimum.minimumFloat(A, b, resArray);
            case i32 -> throw new UnsupportedOperationException();
            case f64 -> Minimum.minimumDouble(A, b, resArray);
            case i64 -> LongComparison.minimum(A, (long) b, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray minimum(NDArray a, int b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Minimum.minimumFloat(A, b, resArray);
            case i32 -> Minimum.minimumInt(A, b, resArray);
            case f64 -> Minimum.minimumDouble(A, b, resArray);
            case i64 -> LongComparison.minimum(A, b, resArray);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray minimum(NDArray a, double b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray resArray = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> throw new UnsupportedOperationException();
            case i32 -> throw new UnsupportedOperationException();
            case f64 -> Minimum.minimumDouble(A, b, resArray);
            default ->
                    throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }

    public static NDArray minimum(NDArray a, long b) {
        DType targetType = TypeUtil.promoteTypes(a.getDType(), TypeUtil.scalarType(b));
        NDArray A = a.cast(targetType);
        NDArray result = JNum.zeros(targetType, a.internalShapeUnsafe());
        return switch (targetType) {
            case f32 -> Minimum.minimumFloat(A, (float) b, result);
            case f64 -> Minimum.minimumDouble(A, b, result);
            case i64 -> LongComparison.minimum(A, b, result);
            default -> throw new UnsupportedOperationException("This dtype " + targetType + " doesn't support this method");
        };
    }
}
