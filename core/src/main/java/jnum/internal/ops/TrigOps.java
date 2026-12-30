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

import java.lang.foreign.Arena;
import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.internal.kernel.trig.*;
import jnum.internal.layout.ShapeUtil;
import jnum.internal.layout.TypeUtil;
import jnum.internal.layout.ValidUtil;

/**
 * High-level orchestration facade for trigonometric and hyperbolic functions.
 *
 * <p>Inverse and two-argument functions handle strided views in logical order and copy overlapping inputs
 * before writing the result.</p>
 */
public final class TrigOps {

    private TrigOps() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    private static DType floatingResultType(DType inputType) {
        if (inputType == DType.i32) return DType.f32;
        if (inputType == DType.i64) return DType.f64;
        return inputType;
    }

    private static void validateI64Result(NDArray input, NDArray result) {
        if (input.getDType() == DType.i64 && result.getDType() != DType.f64) {
            throw new IllegalArgumentException("Result dtype must be f64 for i64 input.");
        }
    }

    // =========================================================================
    // Trigonometric Operations
    // =========================================================================

    /** Computes element-wise sine, converting integer inputs to float32. */
    public static NDArray sin(NDArray a) {
        return sin(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray sin(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Sin.sinFloat(safeThis, res);
            case f64 -> Sin.sinDouble(safeThis, res);
            case i32 -> Sin.sinInt(safeThis, res);
            case i64 -> Sin.sinDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray sin(NDArray a, Arena arena) {
        return sin(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray cos(NDArray a) {
        return cos(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray cos(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Cos.cosFloat(safeThis, res);
            case f64 -> Cos.cosDouble(safeThis, res);
            case i32 -> Cos.cosInt(safeThis, res);
            case i64 -> Cos.cosDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray cos(NDArray a, Arena arena) {
        return cos(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray tan(NDArray a) {
        return tan(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray tan(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Tan.tanFloat(safeThis, res);
            case f64 -> Tan.tanDouble(safeThis, res);
            case i32 -> Tan.tanInt(safeThis, res);
            case i64 -> Tan.tanDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray tan(NDArray a, Arena arena) {
        return tan(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray sinh(NDArray a) {
        return sinh(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray sinh(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Sinh.sinhFloat(safeThis, res);
            case f64 -> Sinh.sinhDouble(safeThis, res);
            case i32 -> Sinh.sinhInt(safeThis, res);
            case i64 -> Sinh.sinhDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray sinh(NDArray a, Arena arena) {
        return sinh(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray cosh(NDArray a) {
        return cosh(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray cosh(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Cosh.coshFloat(safeThis, res);
            case f64 -> Cosh.coshDouble(safeThis, res);
            case i32 -> Cosh.coshInt(safeThis, res);
            case i64 -> Cosh.coshDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray cosh(NDArray a, Arena arena) {
        return cosh(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray tanh(NDArray a) {
        return tanh(a, JNum.zeros(floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray tanh(NDArray a, NDArray res) {
        validateI64Result(a, res);
        NDArray safeThis = a.isContiguous() ? a : a.contiguous();
        return switch (a.getDType()) {
            case f32 -> Tanh.tanhFloat(safeThis, res);
            case f64 -> Tanh.tanhDouble(safeThis, res);
            case i32 -> Tanh.tanhInt(safeThis, res);
            case i64 -> Tanh.tanhDouble(safeThis.cast(DType.f64), res);
            default -> throw new UnsupportedOperationException("This dtype " + safeThis.getDType() + " doesn't support this method");
        };
    }

    public static NDArray tanh(NDArray a, Arena arena) {
        return tanh(a, JNum.zeros(arena, floatingResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    // Inverse trigonometric functions
    private static DType inverseResultType(DType type) {
        return switch (type) {
            case f32, f64, i32, i64 -> floatingResultType(type);
            default -> throw new UnsupportedOperationException("Unsupported inverse trigonometric dtype: " + type);
        };
    }

    private static void validateLayout(NDArray a, boolean output) {
        // A reversed slice starts at its last element. Its MemorySegment cannot
        // address negative offsets. Reject it before writing even the first lane.
        if (a.getSize() == 0) return;
        long[] shape = a.internalShapeUnsafe();
        long[] strides = a.internalStridesUnsafe();
        for (int axis = 0; axis < shape.length; axis++) {
            if (shape[axis] <= 1) continue;
            if (strides[axis] < 0) {
                throw new IllegalArgumentException("Negative strides are not supported.");
            }
            if (output && strides[axis] == 0) {
                throw new IllegalArgumentException("A broadcast view cannot store distinct results.");
            }
        }
    }

    private static NDArray operand(NDArray input, NDArray out) {
        ValidUtil.validateResultArray(out, inverseResultType(input.getDType()), input.internalShapeUnsafe());
        validateLayout(input, false);
        validateLayout(out, true);
        // Views may alias the destination even when the two arrays are distinct.
        if (out.getSize() != 0 && input.getData().asOverlappingSlice(out.getData()).isPresent()) {
            return input.copy();
        }
        return input;
    }

    /** Computes element-wise arc sine in radians. */
    public static NDArray asin(NDArray a) {
        return asin(a, Arena.ofAuto());
    }

    public static NDArray asin(NDArray a, Arena arena) {
        return asin(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray asin(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Math::asin);
        }
        return switch (input.getDType()) {
            case f32 -> Asin.asinFloat(input, res);
            case f64 -> Asin.asinDouble(input, res);
            case i32 -> Asin.asinInt(input, res);
            case i64 -> Asin.asinLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported asin dtype: " + input.getDType());
        };
    }

    /** Computes element-wise arc cosine in radians. */
    public static NDArray acos(NDArray a) {
        return acos(a, Arena.ofAuto());
    }

    public static NDArray acos(NDArray a, Arena arena) {
        return acos(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray acos(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Math::acos);
        }
        return switch (input.getDType()) {
            case f32 -> Acos.acosFloat(input, res);
            case f64 -> Acos.acosDouble(input, res);
            case i32 -> Acos.acosInt(input, res);
            case i64 -> Acos.acosLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported acos dtype: " + input.getDType());
        };
    }

    /** Computes element-wise arc tangent in radians. */
    public static NDArray atan(NDArray a) {
        return atan(a, Arena.ofAuto());
    }

    public static NDArray atan(NDArray a, Arena arena) {
        return atan(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray atan(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Math::atan);
        }
        return switch (input.getDType()) {
            case f32 -> Atan.atanFloat(input, res);
            case f64 -> Atan.atanDouble(input, res);
            case i32 -> Atan.atanInt(input, res);
            case i64 -> Atan.atanLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported atan dtype: " + input.getDType());
        };
    }

    // Inverse hyperbolic functions
    /** Computes element-wise inverse hyperbolic sine. */
    public static NDArray asinh(NDArray a) {
        return asinh(a, Arena.ofAuto());
    }

    public static NDArray asinh(NDArray a, Arena arena) {
        return asinh(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray asinh(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Asinh::scalar);
        }
        return switch (input.getDType()) {
            case f32 -> Asinh.asinhFloat(input, res);
            case f64 -> Asinh.asinhDouble(input, res);
            case i32 -> Asinh.asinhInt(input, res);
            case i64 -> Asinh.asinhLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported asinh dtype: " + input.getDType());
        };
    }

    /** Computes element-wise inverse hyperbolic cosine. */
    public static NDArray acosh(NDArray a) {
        return acosh(a, Arena.ofAuto());
    }

    public static NDArray acosh(NDArray a, Arena arena) {
        return acosh(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray acosh(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Acosh::scalar);
        }
        return switch (input.getDType()) {
            case f32 -> Acosh.acoshFloat(input, res);
            case f64 -> Acosh.acoshDouble(input, res);
            case i32 -> Acosh.acoshInt(input, res);
            case i64 -> Acosh.acoshLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported acosh dtype: " + input.getDType());
        };
    }

    /** Computes element-wise inverse hyperbolic tangent. */
    public static NDArray atanh(NDArray a) {
        return atanh(a, Arena.ofAuto());
    }

    public static NDArray atanh(NDArray a, Arena arena) {
        return atanh(a, JNum.zeros(arena, inverseResultType(a.getDType()), a.internalShapeUnsafe()));
    }

    public static NDArray atanh(NDArray a, NDArray res) {
        NDArray input = operand(a, res);
        if (!input.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(input, res, Atanh::scalar);
        }
        return switch (input.getDType()) {
            case f32 -> Atanh.atanhFloat(input, res);
            case f64 -> Atanh.atanhDouble(input, res);
            case i32 -> Atanh.atanhInt(input, res);
            case i64 -> Atanh.atanhLong(input, res);
            default -> throw new UnsupportedOperationException("Unsupported atanh dtype: " + input.getDType());
        };
    }

    // Two-argument functions follow Add's promotion and broadcasting rules,
    // with a floating-point result even for two integer operands.
    private static DType binaryType(NDArray a, NDArray b) {
        if (a.getDType() == DType.bool || b.getDType() == DType.bool) {
            throw new UnsupportedOperationException("Trigonometric operations require numeric inputs.");
        }
        return TypeUtil.promoteTypes(a.getDType(), b.getDType());
    }

    private static long[] checkedBroadcastShape(NDArray a, NDArray b, DType resultType) {
        long[] shape = ShapeUtil.calculateBroadcastShape(a.internalShapeUnsafe(), b.internalShapeUnsafe());
        // A zero axis makes the result empty even if earlier axes would overflow.
        for (long dim : shape) {
            if (dim == 0) return shape;
        }

        // Two small broadcast views can have a result too large to address.
        // Include the element width so the allocation size cannot wrap either.
        long bytes = resultType.layout.byteSize();
        try {
            for (long dim : shape) {
                bytes = Math.multiplyExact(bytes, dim);
            }
        } catch (ArithmeticException ex) {
            throw new IllegalArgumentException("Broadcast result is too large.", ex);
        }
        validateLayout(a, false);
        validateLayout(b, false);
        return shape;
    }

    private static void validateBinaryResult(NDArray a, NDArray b, DType resultType, NDArray res) {
        long[] shape = checkedBroadcastShape(a, b, resultType);
        ValidUtil.validateResultArray(res, resultType, shape);
        if (res.getData().isReadOnly()) {
            throw new IllegalArgumentException("Result array must be writable.");
        }
        validateLayout(res, true);
    }

    private static NDArray binaryOperand(NDArray input, DType type, NDArray out) {
        // Convert or snapshot before broadcasting so a repeated row is copied only once.
        if (input.getDType() != type) {
            // copy() traverses a view with one iterator instead of allocating coordinates per element.
            NDArray dense = input.isContiguous() ? input : input.copy();
            input = dense.cast(type);
        } else if (input.getData().asOverlappingSlice(out.getData()).isPresent()) {
            input = input.copy();
        }
        return input.broadcastTo(out.internalShapeUnsafe());
    }

    /** Computes the element-wise polar angle in radians, with y first. */
    public static NDArray atan2(NDArray y, NDArray x) {
        return atan2(y, x, Arena.ofAuto());
    }

    public static NDArray atan2(NDArray y, NDArray x, Arena arena) {
        DType type = binaryType(y, x);
        DType resultType = floatingResultType(type);
        long[] shape = checkedBroadcastShape(y, x, resultType);
        return atan2(y, x, JNum.zeros(arena, resultType, shape), type);
    }

    public static NDArray atan2(NDArray y, NDArray x, NDArray res) {
        DType type = binaryType(y, x);
        validateBinaryResult(y, x, floatingResultType(type), res);
        return atan2(y, x, res, type);
    }

    private static NDArray atan2(NDArray y, NDArray x, NDArray res, DType type) {
        if (res.getSize() == 0) return res;

        NDArray left = binaryOperand(y, type, res);
        NDArray right = binaryOperand(x, type, res);
        if (!left.isContiguous() || !right.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(left, right, res, Math::atan2);
        }
        return switch (type) {
            case f32 -> Atan2.atan2Float(left, right, res);
            case f64 -> Atan2.atan2Double(left, right, res);
            case i32 -> Atan2.atan2Int(left, right, res);
            case i64 -> Atan2.atan2Long(left, right, res);
            default -> throw new UnsupportedOperationException("Unsupported atan2 dtype: " + type);
        };
    }

    /** Computes the element-wise Euclidean length of the two coordinates. */
    public static NDArray hypot(NDArray a, NDArray b) {
        return hypot(a, b, Arena.ofAuto());
    }

    public static NDArray hypot(NDArray a, NDArray b, Arena arena) {
        DType type = binaryType(a, b);
        DType resultType = floatingResultType(type);
        long[] shape = checkedBroadcastShape(a, b, resultType);
        return hypot(a, b, JNum.zeros(arena, resultType, shape), type);
    }

    public static NDArray hypot(NDArray a, NDArray b, NDArray res) {
        DType type = binaryType(a, b);
        validateBinaryResult(a, b, floatingResultType(type), res);
        return hypot(a, b, res, type);
    }

    private static NDArray hypot(NDArray a, NDArray b, NDArray res, DType type) {
        if (res.getSize() == 0) return res;

        NDArray left = binaryOperand(a, type, res);
        NDArray right = binaryOperand(b, type, res);
        if (!left.isContiguous() || !right.isContiguous() || !res.isContiguous()) {
            return TrigKernel.strided(left, right, res, Math::hypot);
        }
        return switch (type) {
            case f32 -> Hypot.hypotFloat(left, right, res);
            case f64 -> Hypot.hypotDouble(left, right, res);
            case i32 -> Hypot.hypotInt(left, right, res);
            case i64 -> Hypot.hypotLong(left, right, res);
            default -> throw new UnsupportedOperationException("Unsupported hypot dtype: " + type);
        };
    }
}
