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

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.testutil.LaneSizes;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.lang.foreign.Arena;
import java.util.function.BinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

class InverseTrigTest {
    private record Unary(String name, UnaryOperator<NDArray> allocate, BinaryOperator<NDArray> into,
                         DoubleUnaryOperator reference) {
        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<Unary> operations() {
        return Stream.of(
            new Unary("asin", JNum::asin, NDArray::asin, Math::asin),
            new Unary("acos", JNum::acos, NDArray::acos, Math::acos),
            new Unary("atan", JNum::atan, NDArray::atan, Math::atan)
        );
    }

    private static void assertValue(double expected, double actual, DType type) {
        if (expected == 0 || !Double.isFinite(expected)) {
            assertEquals(expected, actual);  // distinguish +0.0 and -0.0
        } else {
            assertEquals(expected, actual, Math.abs(expected) * (type == DType.f32 ? 3e-6 : 2e-12));
        }
    }

    @ParameterizedTest(name = "{0} SIMD lanes and tails")
    @MethodSource("operations")
    void lanesAndTails(Unary op) {
        double[] samples = {-0.0, 0.0, 0.05, -0.15, 0.5, -0.75, 1, -1,
                            1.01, 2, -2, 1e30, -1e30, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        for (DType type : new DType[]{DType.f32, DType.f64, DType.i32, DType.i64}) {
            boolean integer = type == DType.i32 || type == DType.i64;
            DType resultType = type == DType.i32 || type == DType.f32 ? DType.f32 : DType.f64;
            int lanes = resultType == DType.f64 ? LaneSizes.VL_F64 : LaneSizes.VL_F32;
            for (long size : LaneSizes.boundarySizes(lanes)) {
                NDArray input = JNum.zeros(type, size);
                for (int i = 0; i < size; i++) {
                    input.set(integer ? i % 5 - 2 : samples[i % samples.length], i);
                }
                NDArray result = op.allocate.apply(input);
                assertEquals(resultType, result.getDType());
                assertArrayEquals(new long[]{size}, result.getShape());
                for (int i = 0; i < size; i++) {
                    assertValue(op.reference.applyAsDouble(input.get(i)), result.get(i), resultType);
                }
            }
        }
    }

    @ParameterizedTest(name = "{0} unrolled blocks, remainder vectors and strided outputs")
    @MethodSource("operations")
    void unrolledBlocksAndRemainders(Unary op) {
        for (DType type : new DType[]{DType.f32, DType.f64, DType.i32, DType.i64}) {
            DType resultType = type == DType.i32 || type == DType.f32 ? DType.f32 : DType.f64;
            int lanes = resultType == DType.f64 ? LaneSizes.VL_F64 : LaneSizes.VL_F32;
            // Five vectors plus one element exercise both the remainder vector and scalar tail.
            for (int size : new int[]{3 * lanes + 1, 4 * lanes - 1, 4 * lanes, 4 * lanes + 1, 5 * lanes + 1}) {
                NDArray input = JNum.zeros(type, size);
                for (int i = 0; i < size; i++) {
                    if (type == DType.i32 || type == DType.i64) input.set(i % 3 - 1, i);
                    else input.set((i + 1.0) / (size + 1), i);
                }
                if (type == DType.i32) {
                    input.setInt(Integer.MIN_VALUE, 0);
                    input.setInt(Integer.MAX_VALUE, size - 1);
                } else if (type == DType.i64) {
                    input.setLong(Long.MIN_VALUE, 0);
                    input.setLong(Long.MAX_VALUE, size - 1);
                }
                NDArray result = op.allocate.apply(input);
                NDArray storage = JNum.ones(resultType, 2L * size);
                NDArray view = storage.slice("::2");
                assertSame(view, op.into.apply(input, view));
                for (int i = 0; i < size; i++) {
                    double expected = op.reference.applyAsDouble(input.get(i));
                    assertValue(expected, result.get(i), resultType);
                    assertValue(expected, storage.get(2L * i), resultType);
                    assertEquals(1.0, storage.get(2L * i + 1));
                }
            }
        }
    }

    @ParameterizedTest(name = "{0} strided input and output")
    @MethodSource("operations")
    void stridedViewsAndOverlappingOutput(Unary op) {
        double[] values = {0.2, 0.3, 0.4, 0.5};
        NDArray input = JNum.from(values.clone(), 2, 2);
        NDArray output = JNum.zeros(DType.f64, 2, 2).transpose();
        NDArray fromView = op.allocate.apply(input.transpose());
        assertSame(output, op.into.apply(input, output));
        // Writing directly into this view would overwrite the next input.
        NDArray alias = input.transpose();
        op.into.apply(input, alias);
        for (int i = 0; i < values.length; i++) {
            double expected = op.reference.applyAsDouble(values[i]);
            assertValue(expected, fromView.get(i % 2, i / 2), DType.f64);
            assertValue(expected, output.get(i / 2, i % 2), DType.f64);
            assertValue(expected, alias.get(i / 2, i % 2), DType.f64);
        }
    }

    @ParameterizedTest(name = "{0} partially overlapping step-two slices")
    @MethodSource("operations")
    void shiftedSlices(Unary op) {
        double[] values = {0.2, 7, 0.3, 7, 0.4, 7, 0.5};
        NDArray data = JNum.from(values.clone(), values.length);
        // The first write would overwrite the second input without a snapshot.
        op.into.apply(data.slice("0:6:2"), data.slice("2:7:2"));
        for (int i = 0; i < values.length; i++) {
            double expected = i > 0 && i % 2 == 0 ? op.reference.applyAsDouble(values[i - 2]) : values[i];
            assertValue(expected, data.get(i), DType.f64);
        }
    }

    @ParameterizedTest(name = "{0} rejects negative strides before writing")
    @MethodSource("operations")
    void negativeStrides(Unary op) {
        NDArray input = JNum.from(new double[]{0.2, 0.3, 0.4}, 3);
        NDArray output = JNum.ones(DType.f64, 3);
        NDArray reversedInput = input.slice("::-1");
        NDArray reversedOutput = output.slice("::-1");
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(reversedInput, output));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(input, reversedOutput));
        for (int i = 0; i < 3; i++) assertEquals(1.0, output.get(i));
    }

    @ParameterizedTest(name = "{0} integer promotion and invalid outputs")
    @MethodSource("operations")
    void typesAndValidation(Unary op) {
        NDArray i32 = JNum.from(new int[]{0, 1}, 2);
        NDArray i64 = JNum.from(new long[]{0, 1}, 2);
        NDArray single = op.allocate.apply(i32);
        NDArray wide = op.allocate.apply(i64);
        assertEquals(DType.f32, single.getDType());
        assertEquals(DType.f64, wide.getDType());
        for (int i = 0; i < 2; i++) {
            assertValue(op.reference.applyAsDouble(i), single.get(i), DType.f32);
            assertValue(op.reference.applyAsDouble(i), wide.get(i), DType.f64);
        }
        NDArray repeated = JNum.zeros(DType.f64, 1).broadcastTo(2);
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(i64, repeated));
        assertThrows(UnsupportedOperationException.class, () -> op.allocate.apply(JNum.zeros(DType.bool, 2)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(i64, JNum.zeros(DType.f32, 2)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(i64, JNum.zeros(DType.f64, 1)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(i64, JNum.zeros(DType.f64, 1, 2)));
    }

    @Test
    void explicitArenaOwnsResult() {
        NDArray a = JNum.from(new double[]{0.5}, 1);
        try (Arena arena = Arena.ofConfined()) {
            assertEquals(arena.scope(), a.asin(arena).getData().scope());
            assertEquals(arena.scope(), JNum.acos(a, arena).getData().scope());
            assertEquals(arena.scope(), JNum.atan(a, arena).getData().scope());
        }
    }
}
