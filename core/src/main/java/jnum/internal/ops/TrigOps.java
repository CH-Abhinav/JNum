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
import jnum.internal.layout.ValidUtil;

/**
 * High-level orchestration facade for trigonometric and hyperbolic functions.
 *
 * <p>Inverse functions handle strided views in logical order and copy overlapping inputs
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
}
