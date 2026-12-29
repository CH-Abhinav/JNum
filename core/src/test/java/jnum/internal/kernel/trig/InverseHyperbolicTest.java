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

class InverseHyperbolicTest {
    private record Unary(String name, UnaryOperator<NDArray> allocate, BinaryOperator<NDArray> into,
                         DoubleUnaryOperator reference) {
        @Override
        public String toString() {
            return name;
        }
    }

    // Independent identities for moderate inputs. Use fixed values near the limits below.
    static Stream<Unary> operations() {
        return Stream.of(
            new Unary("asinh", JNum::asinh, NDArray::asinh,
                    x -> Math.copySign(Math.log(Math.abs(x) + Math.hypot(x, 1)), x)),
            new Unary("acosh", JNum::acosh, NDArray::acosh,
                    x -> x < 1 ? Double.NaN : Math.log(x + Math.sqrt(x * x - 1))),
            new Unary("atanh", JNum::atanh, NDArray::atanh,
                    x -> (Math.log1p(x) - Math.log1p(-x)) / 2)
        );
    }

    private static void assertValue(double expected, double actual, DType type) {
        if (expected == 0 || !Double.isFinite(expected)) {
            assertEquals(expected, actual);  // includes the sign of zero
        } else {
            assertEquals(expected, actual, Math.abs(expected) * (type == DType.f32 ? 3e-6 : 2e-12));
        }
    }

    @ParameterizedTest(name = "{0} vector blocks, remainders and integer promotion")
    @MethodSource("operations")
    void vectorBlocksAndTails(Unary op) {
        double[] values = {-0.0, 0.0, -0.15, 0.05, 0.5, -0.75, -1, 1, -2, 2, 3, 1.25,
                           Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY};
        for (DType type : new DType[]{DType.f32, DType.f64, DType.i32, DType.i64}) {
            boolean integer = type == DType.i32 || type == DType.i64;
            DType output = type == DType.f32 || type == DType.i32 ? DType.f32 : DType.f64;
            int lanes = output == DType.f32 ? LaneSizes.VL_F32 : LaneSizes.VL_F64;
            for (int size : new int[]{0, 1, lanes - 1, lanes, 2 * lanes, 3 * lanes + 1, 5 * lanes + 1, 1025}) {
                NDArray input = JNum.zeros(type, size);
                for (int i = 0; i < size; i++) {
                    input.set(integer ? i % 7 - 3 : values[i % values.length], i);
                }
                // Detect accidental narrowing to 32 bits in both vector and scalar code.
                if (type == DType.i64 && size > 0) {
                    input.setLong(1L << 40, 0);
                    input.setLong(1L << 40, size - 1);
                }
                NDArray result = op.allocate.apply(input);
                assertEquals(output, result.getDType());
                assertArrayEquals(input.getShape(), result.getShape());
                for (int i = 0; i < size; i++) {
                    assertValue(op.reference.applyAsDouble(input.get(i)), result.get(i), output);
                }
            }
        }
    }

    @Test
    void extremeValuesInVectorAndScalarPaths() {
        for (DType type : new DType[]{DType.f32, DType.f64}) {
            boolean single = type == DType.f32;
            double large = single ? 1e30 : 1e250;
            double tiny = single ? -1e-30 : -1e-250;
            double aboveOne = single ? Math.nextUp(1f) : Math.nextUp(1.0);
            double belowOne = single ? Math.nextDown(1f) : Math.nextDown(1.0);
            double largeResult = single ? 69.77069997038132 : 576.3394204290713;
            double nearOne = single ? 0.0004882812451493617 : 2.1073424255447014e-8;
            double nearPole = single ? 8.664339742098155 : 18.714973875118524;

            checkEdge(type, JNum::asinh, large, largeResult);
            checkEdge(type, JNum::asinh, -large, -largeResult);
            checkEdge(type, JNum::asinh, tiny, tiny);
            checkEdge(type, JNum::asinh, -0.0, -0.0);
            checkEdge(type, JNum::acosh, large, largeResult);
            checkEdge(type, JNum::acosh, -large, Double.NaN);
            checkEdge(type, JNum::acosh, aboveOne, nearOne);
            checkEdge(type, JNum::acosh, belowOne, Double.NaN);
            checkEdge(type, JNum::atanh, aboveOne, Double.NaN);
            checkEdge(type, JNum::atanh, belowOne, nearPole);
            checkEdge(type, JNum::atanh, -belowOne, -nearPole);
            checkEdge(type, JNum::atanh, tiny, tiny);
            checkEdge(type, JNum::atanh, -0.0, -0.0);
        }
    }

    private static void checkEdge(DType type, UnaryOperator<NDArray> op, double value, double expected) {
        // Put the same edge case in a vector lane and in the scalar tail.
        int lanes = type == DType.f32 ? LaneSizes.VL_F32 : LaneSizes.VL_F64;
        int last = 2 * lanes;
        NDArray input = JNum.zeros(type, last + 1);
        input.set(value, 0);
        input.set(value, last);
        NDArray result = op.apply(input);
        assertValue(expected, result.get(0), type);
        assertValue(expected, result.get(last), type);
    }

    @ParameterizedTest(name = "{0} exceptional values do not affect adjacent lanes")
    @MethodSource("operations")
    void mixedLanes(Unary op) {
        for (DType type : new DType[]{DType.f32, DType.f64}) {
            int lanes = type == DType.f32 ? LaneSizes.VL_F32 : LaneSizes.VL_F64;
            double large = type == DType.f32 ? 1e30 : 1e250;
            double ordinary = op.name.equals("acosh") ? 2.0 : 0.5;
            NDArray input = JNum.zeros(type, 2 * lanes);
            // Only the first lane needs the large-input or out-of-domain branch.
            input.set(large, 0);
            for (int i = 1; i < 2 * lanes; i++) input.set(ordinary, i);

            NDArray result = op.allocate.apply(input);
            double largeResult = type == DType.f32 ? 69.77069997038132 : 576.3394204290713;
            assertValue(op.name.equals("atanh") ? Double.NaN : largeResult, result.get(0), type);
            double expected = op.reference.applyAsDouble(ordinary);
            for (int i = 1; i < 2 * lanes; i++) assertValue(expected, result.get(i), type);
        }
    }

    @ParameterizedTest(name = "{0} matrices, transposes and broadcasting")
    @MethodSource("operations")
    void matrixViews(Unary op) {
        float[] values = op.name.equals("acosh")
                ? new float[]{1, 2, 3, 4, 5, 6} : new float[]{0, 0.25f, 0.5f, -0.25f, -0.5f, 0.75f};
        NDArray matrix = JNum.from(values, 2, 3);
        NDArray dense = op.allocate.apply(matrix);
        NDArray transposed = op.allocate.apply(matrix.transpose());
        assertArrayEquals(new long[]{2, 3}, dense.getShape());
        assertArrayEquals(new long[]{3, 2}, transposed.getShape());

        NDArray repeated = matrix.slice("0:1, :").broadcastTo(2, 3);
        NDArray output = JNum.zeros(DType.f32, 3, 2).transpose();
        assertSame(output, op.into.apply(repeated, output));
        for (int row = 0; row < 2; row++) {
            for (int col = 0; col < 3; col++) {
                double expected = op.reference.applyAsDouble(values[row * 3 + col]);
                assertValue(expected, dense.get(row, col), DType.f32);
                assertValue(expected, transposed.get(col, row), DType.f32);
                assertValue(op.reference.applyAsDouble(values[col]), output.get(row, col), DType.f32);
            }
        }
        // The same storage can be read twice but cannot hold two distinct rows.
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(matrix, repeated));
    }

    @ParameterizedTest(name = "{0} writes only the selected float elements")
    @MethodSource("operations")
    void stridedFloatOutput(Unary op) {
        float[] values = op.name.equals("acosh") ? new float[]{1, 2, 3} : new float[]{0.125f, 0.25f, 0.5f};
        NDArray storage = JNum.ones(DType.f32, 6);
        NDArray output = storage.slice("0:6:2");
        assertSame(output, op.into.apply(JNum.from(values, 3), output));
        for (int i = 0; i < 3; i++) {
            assertValue(op.reference.applyAsDouble(values[i]), storage.get(2 * i), DType.f32);
            assertEquals(1.0, storage.get(2 * i + 1));
        }
    }

    @ParameterizedTest(name = "{0} overlapping step-two views and invalid outputs")
    @MethodSource("operations")
    void stridedViewsAndValidation(Unary op) {
        double[] values = op.name.equals("acosh")
                ? new double[]{1, 7, 2, 7, 3, 7, 4} : new double[]{0.1, 7, 0.2, 7, 0.3, 7, 0.4};
        NDArray data = JNum.from(values, values.length);
        NDArray input = data.slice("0:6:2");
        NDArray output = data.slice("2:7:2");
        NDArray separate = op.allocate.apply(input);
        // The first write would destroy the second input without overlap protection.
        assertSame(output, op.into.apply(input, output));
        for (int i = 0; i < 3; i++) {
            double expected = op.reference.applyAsDouble(values[2 * i]);
            assertValue(expected, separate.get(i), DType.f64);
            assertValue(expected, output.get(i), DType.f64);
            assertEquals(7, data.get(2 * i + 1));
        }
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(input, JNum.zeros(DType.f32, 3)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(input, JNum.zeros(DType.f64, 2)));
        assertThrows(UnsupportedOperationException.class, () -> op.allocate.apply(JNum.zeros(DType.bool, 3)));
        NDArray dest = JNum.ones(DType.f64, 3);
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(input, dest.slice("::-1")));
        for (int i = 0; i < 3; i++) assertEquals(1.0, dest.get(i));
    }

    @Test
    void explicitArenaOwnsResults() {
        NDArray input = JNum.from(new double[]{1}, 1);
        try (Arena arena = Arena.ofConfined()) {
            assertEquals(arena.scope(), JNum.asinh(input, arena).getData().scope());
            assertEquals(arena.scope(), input.acosh(arena).getData().scope());
            assertEquals(arena.scope(), JNum.atanh(input, arena).getData().scope());
        }
    }
}
