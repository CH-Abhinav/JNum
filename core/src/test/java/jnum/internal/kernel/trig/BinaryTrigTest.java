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
import java.util.function.DoubleBinaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

class BinaryTrigTest {
    private interface Into {
        NDArray apply(NDArray left, NDArray right, NDArray out);
    }

    private record Binary(String name, BinaryOperator<NDArray> allocate, Into into, DoubleBinaryOperator reference) {
        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<Binary> operations() {
        return Stream.of(
            new Binary("atan2", JNum::atan2, NDArray::atan2, Math::atan2),
            new Binary("hypot", JNum::hypot, NDArray::hypot, Math::hypot)
        );
    }

    private static void assertValue(double expected, double actual, DType type) {
        if (expected == 0 || !Double.isFinite(expected)) {
            assertEquals(expected, actual); // includes the sign of zero
        } else {
            assertEquals(expected, actual, Math.abs(expected) * (type == DType.f32 ? 3e-6 : 2e-12));
        }
    }

    @ParameterizedTest(name = "{0} vector blocks, remainders and scalar tails")
    @MethodSource("operations")
    void vectorBlocksAndTails(Binary op) {
        for (DType type : new DType[]{DType.f32, DType.f64, DType.i32, DType.i64}) {
            DType output = type == DType.f32 || type == DType.i32 ? DType.f32 : DType.f64;
            int lanes = output == DType.f32 ? LaneSizes.VL_F32 : LaneSizes.VL_F64;
            for (int size : new int[]{1, lanes - 1, lanes, 2 * lanes, 3 * lanes + 1, 1025}) {
                NDArray a = JNum.zeros(type, size);
                NDArray b = JNum.zeros(type, size);
                for (int i = 0; i < size; i++) {
                    a.set(i % 7 - 3, i);
                    b.set(i % 5 - 2, i);
                }
                if (type == DType.i64 && size > 0) {
                    a.setLong(1L << 40, 0);
                    b.setLong(-(1L << 41), size - 1);
                }
                NDArray result = op.allocate.apply(a, b);
                assertEquals(output, result.getDType());
                assertArrayEquals(new long[]{size}, result.getShape());
                for (int i = 0; i < size; i++) {
                    assertValue(op.reference.applyAsDouble(a.get(i), b.get(i)), result.get(i), output);
                }
            }
        }
    }

    @ParameterizedTest(name = "{0} signed zeros, infinities and extreme magnitudes")
    @MethodSource("operations")
    void specialValues(Binary op) {
        double inf = Double.POSITIVE_INFINITY;
        for (DType type : new DType[]{DType.f32, DType.f64}) {
            double large = type == DType.f32 ? 1e30 : 1e250;
            double small = type == DType.f32 ? 1e-30 : 1e-250;
            double[] y = {0, -0.0, 0, -0.0, 1, -1, inf, -inf, Double.NaN, inf, Double.NaN, large, small};
            double[] x = {0, 0, -0.0, -0.0, -2, 2, -inf, inf, inf, Double.NaN, 1, large, small};
            // Repeat each pair in the main loop and the tail, even on narrow vectors.
            int last = 2 * (type == DType.f32 ? LaneSizes.VL_F32 : LaneSizes.VL_F64);
            for (int i = 0; i < y.length; i++) {
                NDArray a = JNum.zeros(type, last + 1);
                NDArray b = JNum.zeros(type, last + 1);
                a.set(y[i], 0);
                a.set(y[i], last);
                b.set(x[i], 0);
                b.set(x[i], last);
                double expected = op.reference.applyAsDouble(a.get(0), b.get(0));
                NDArray result = op.allocate.apply(a, b);
                assertValue(expected, result.get(0), type);
                assertValue(expected, result.get(last), type);
            }
        }
    }

    @ParameterizedTest(name = "{0} mixed types and two-way broadcasting")
    @MethodSource("operations")
    void broadcastIntoTranspose(Binary op) {
        // The first integer cannot be represented exactly as a float.
        int[] values = {16_777_217, -3};
        double[] row = {4, -2, 1};
        NDArray a = JNum.from(new int[]{values[0], 7, values[1], 7}, 2, 2).slice(":, 0:1");
        NDArray b = JNum.from(new double[]{4, 7, -2, 7, 1, 7}, 6).slice("::2");
        NDArray result = op.allocate.apply(a, b);
        assertArrayEquals(new long[]{2, 3}, result.getShape());
        assertEquals(DType.f64, result.getDType());
        NDArray out = JNum.zeros(DType.f64, 3, 2).transpose();
        assertSame(out, op.into.apply(a, b, out));
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                double expected = op.reference.applyAsDouble(values[i], row[j]);
                assertValue(expected, result.get(i, j), DType.f64);
                assertValue(expected, out.get(i, j), DType.f64);
            }
        }
        NDArray empty = op.allocate.apply(JNum.zeros(DType.f32, 0, 1), JNum.ones(DType.i64, 3));
        assertArrayEquals(new long[]{0, 3}, empty.getShape());
        assertEquals(DType.f64, empty.getDType());
    }

    @ParameterizedTest(name = "{0} output overlaps both operands")
    @MethodSource("operations")
    void overlappingSlices(Binary op) {
        // The first write would clobber both the repeated value and the next right operand.
        NDArray data = JNum.from(new float[]{3, 4, 5, 6}, 4);
        NDArray left = data.slice("1:2");
        NDArray right = data.slice("0:3");
        NDArray out = data.slice("1:4");
        assertSame(out, op.into.apply(left, right, out));
        assertEquals(3, data.get(0));
        for (int i = 0; i < 3; i++) {
            assertValue(op.reference.applyAsDouble(4, i + 3), data.get(i + 1), DType.f32);
        }
    }

    @ParameterizedTest(name = "{0} validates inputs and output before writing")
    @MethodSource("operations")
    void invalidOperands(Binary op) {
        NDArray a = JNum.ones(DType.f64, 3);
        NDArray b = JNum.zeros(DType.f64, 3);
        NDArray out = JNum.ones(DType.f64, 3);
        NDArray bool = JNum.zeros(DType.bool, 3);
        assertThrows(UnsupportedOperationException.class, () -> op.allocate.apply(bool, b));
        assertThrows(UnsupportedOperationException.class, () -> op.allocate.apply(a, bool));
        assertThrows(IllegalArgumentException.class, () -> op.allocate.apply(a, JNum.zeros(DType.f64, 2)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a, b, JNum.zeros(DType.f32, 3)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a, b, JNum.zeros(DType.f64, 1, 3)));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a.slice("::-1"), b, out));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a, b.slice("::-1"), out));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a, b, out.slice("::-1")));
        assertThrows(IllegalArgumentException.class, () -> op.into.apply(a, b, out.slice("0:1").broadcastTo(3)));
        for (int i = 0; i < 3; i++) assertEquals(1.0, out.get(i));
    }

    @ParameterizedTest(name = "{0} distinguishes overflow from a genuinely empty broadcast")
    @MethodSource("operations")
    void broadcastSizeLimits(Binary op) {
        // Both views share a single element. Only the broadcast result would be too large.
        NDArray unit = JNum.ones(DType.f64, 1);
        long n = 1L << 32;
        NDArray column = unit.broadcastTo(n, 1);
        NDArray row = unit.broadcastTo(1, n);
        assertThrows(IllegalArgumentException.class, () -> op.allocate.apply(column, row));

        // 2^62 elements fit in a long, but the corresponding byte count does not.
        NDArray shorterColumn = unit.broadcastTo(1L << 31, 1);
        NDArray shorterRow = unit.broadcastTo(1, 1L << 31);
        assertThrows(IllegalArgumentException.class, () -> op.allocate.apply(shorterColumn, shorterRow));

        NDArray empty = op.allocate.apply(unit.broadcastTo(n, 1, 0), unit.broadcastTo(1, n, 1));
        assertArrayEquals(new long[]{n, n, 0}, empty.getShape());
        assertEquals(0, empty.getSize());
    }

    @ParameterizedTest(name = "{0} rejects read-only output for scalar and vector sizes")
    @MethodSource("operations")
    void readOnlyOutput(Binary op) {
        for (int size : new int[]{1, 2 * LaneSizes.VL_F64 + 1}) {
            NDArray input = JNum.ones(DType.f64, size);
            NDArray storage = JNum.zeros(DType.f64, size);
            NDArray out = NDArray.ofRaw(storage.getDataReadOnly(), storage.getShape(), new long[]{1}, DType.f64);
            assertThrows(IllegalArgumentException.class, () -> op.into.apply(input, input, out));
        }
    }

    @Test
    void publicOverloadsAndArgumentOrder() {
        NDArray y = JNum.from(new double[]{3, 0}, 2, 1);
        NDArray x = JNum.from(new double[]{0, -1, 4}, 1, 3);
        double[][] angles = {{Math.PI / 2, Math.atan2(3, -1), Math.atan2(3, 4)}, {0, Math.PI, 0}};
        double[][] lengths = {{3, Math.sqrt(10), 5}, {0, 1, 4}};
        assertGrid(angles, JNum.atan2(y, x));
        assertGrid(angles, y.atan2(x));
        assertGrid(lengths, JNum.hypot(y, x));
        assertGrid(lengths, y.hypot(x));

        try (Arena arena = Arena.ofConfined()) {
            for (NDArray result : new NDArray[]{JNum.atan2(y, x, arena), y.atan2(x, arena)}) {
                assertEquals(arena.scope(), result.getData().scope());
                assertGrid(angles, result);
            }
            for (NDArray result : new NDArray[]{JNum.hypot(y, x, arena), y.hypot(x, arena)}) {
                assertEquals(arena.scope(), result.getData().scope());
                assertGrid(lengths, result);
            }
        }

        // Give each overload fresh storage so a missing write cannot reuse a previous result.
        NDArray out = JNum.zeros(DType.f64, 2, 3);
        assertSame(out, JNum.atan2(y, x, out));
        assertGrid(angles, out);
        out = JNum.zeros(DType.f64, 2, 3);
        assertSame(out, y.atan2(x, out));
        assertGrid(angles, out);
        out = JNum.zeros(DType.f64, 2, 3);
        assertSame(out, JNum.hypot(y, x, out));
        assertGrid(lengths, out);
        out = JNum.zeros(DType.f64, 2, 3);
        assertSame(out, y.hypot(x, out));
        assertGrid(lengths, out);
    }

    private static void assertGrid(double[][] expected, NDArray actual) {
        assertArrayEquals(new long[]{2, 3}, actual.getShape());
        assertEquals(DType.f64, actual.getDType());
        for (int i = 0; i < expected.length; i++) {
            for (int j = 0; j < expected[i].length; j++) {
                assertValue(expected[i][j], actual.get(i, j), DType.f64);
            }
        }
    }
}
