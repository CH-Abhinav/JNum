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
package jnum;

import java.util.Arrays;
import java.util.function.LongBinaryOperator;
import java.util.function.LongUnaryOperator;
import jnum.internal.layout.TypeUtil;
import jnum.stat.Stats;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class I64DTypeTest {

    @Test
    void factoriesAccessAndCastPreserveValuesBeyondDoublePrecision() {
        long large = 9_007_199_254_740_993L;
        NDArray array = JNum.from(new long[]{large, Long.MIN_VALUE, Long.MAX_VALUE}, 3);

        assertEquals(DType.i64, array.getDType());
        assertEquals(large, array.getLong(0));
        assertEquals(Long.MIN_VALUE, array.getFlatLong(1));
        assertEquals(Long.MAX_VALUE, array.getLong(2));
        assertEquals(DType.f64, array.cast(DType.f64).getDType());
    }

    @Test
    void arithmeticBroadcastingAndLongScalarKeepI64Values() {
        long large = 9_007_199_254_740_993L;
        NDArray left = JNum.from(new long[]{large, 2, 3, 4}, 2, 2);
        NDArray right = JNum.from(new long[]{1, 2}, 2, 1);

        NDArray sum = left.add(right);
        assertEquals(DType.i64, sum.getDType());
        assertArrayEquals(new long[]{large + 1, 3, 5, 6}, new long[]{
            sum.getLong(0, 0), sum.getLong(0, 1), sum.getLong(1, 0), sum.getLong(1, 1)
        });
        assertEquals(large - 1, left.sub(1L).getLong(0, 0));
        assertEquals(large * 2, left.mul(2L).getLong(0, 0));
        assertEquals(large / 2, left.div(2L).getLong(0, 0));
        assertEquals(large + 1, left.transpose().add(1L).getLong(0, 0));
        assertEquals(large + 1, left.maximum(large + 1).getLong(0, 0));
        assertEquals(large - 1, left.minimum(large - 1).getLong(0, 0));
    }

    @Test
    void reductionsAndPromotionPreserveIntegerSemantics() {
        NDArray array = JNum.from(new long[]{Long.MAX_VALUE, 2, -4, 8}, 2, 2);
        NDArray axisSum = array.sum(1);

        assertEquals(DType.i64, axisSum.getDType());
        assertEquals(Long.MAX_VALUE + 2, axisSum.getLong(0));
        assertEquals(4L, axisSum.getLong(1));
        assertEquals(Long.MAX_VALUE, array.maxLong());
        assertEquals(-4L, array.minLong());
        assertEquals(Long.MAX_VALUE + 6, array.sumLong());
        assertEquals(6.0, JNum.from(new long[]{1, 2, 3}, 3)
            .dot(JNum.from(new long[]{1, 1, 1}, 3)));

        assertEquals(DType.f64, array.add(1.0f).getDType());
        assertEquals(DType.i64, TypeUtil.promoteTypes(DType.i32, DType.i64));
    }

    @Test
    void matrixMultiplicationAndExpressionEvaluationSupportI64() {
        NDArray a = JNum.from(new long[]{1, 2, 3, 4}, 2, 2);
        NDArray b = JNum.from(new long[]{5, 6, 7, 8}, 2, 2);

        NDArray product = a.matmul(b);
        assertArrayEquals(new long[]{19, 22, 43, 50}, new long[]{
            product.getLong(0, 0), product.getLong(0, 1),
            product.getLong(1, 0), product.getLong(1, 1)
        });

        NDArray expression = JNum.eval("$0 + $0", JNum.from(new long[]{9_007_199_254_740_993L}, 1));
        assertEquals(18_014_398_509_481_986L, expression.getLong(0));
    }

    @Test
    void expressionEvaluationPreservesLargeIntegerLiterals() {
        NDArray zero = JNum.from(new long[]{0}, 1);
        NDArray integerLiteral = JNum.eval("$0 + 9007199254740993", zero);
        NDArray decimalIntegerLiteral = JNum.eval("$0 + 9007199254740993.0", zero);
        NDArray maximumIntegerLiteral = JNum.eval("$0 + 9223372036854775807", zero);
        NDArray minimumLongExpression = JNum.eval("$0 - 9223372036854775807 - 1", zero);

        assertEquals(9_007_199_254_740_993L, integerLiteral.getLong(0));
        assertEquals(9_007_199_254_740_993L, decimalIntegerLiteral.getLong(0));
        assertEquals(Long.MAX_VALUE, maximumIntegerLiteral.getLong(0));
        assertEquals(Long.MIN_VALUE, minimumLongExpression.getLong(0));
    }

    @Test
    void floatingUnaryOperationsPromoteI64ToF64() {
        NDArray array = JNum.from(new long[]{1L, 4L}, 2);

        assertEquals(DType.i64, array.abs().getDType());
        assertEquals(DType.f64, array.sqrt().getDType());
        assertEquals(2.0, array.sqrt().getDouble(1));
        assertEquals(DType.f64, array.sin().getDType());
        assertEquals(Math.sin(4.0), array.sin().getDouble(1), 1e-12);
    }

    @Test
    void longArangeDoesNotRoundLargeBounds() {
        long start = 9_007_199_254_740_993L;
        NDArray range = JNum.arange(start, start + 3, 1, DType.i64);

        assertEquals(DType.i64, range.getDType());
        assertArrayEquals(new long[]{start, start + 1, start + 2}, new long[]{
            range.getLong(0), range.getLong(1), range.getLong(2)
        });
    }

    @Test
    void statisticsAndSequenceOperationsSupportI64() {
        long large = 9_007_199_254_740_993L;
        NDArray array = JNum.from(new long[]{large, large + 1, large + 2, large + 1, large + 4, large + 9}, 2, 3);

        assertEquals((double) (large + 1), Stats.mode(array));
        NDArray mode = Stats.mode(array, 1);
        assertEquals(DType.i64, mode.getDType());
        assertEquals(large, mode.getLong(0));
        assertEquals(large + 1, mode.getLong(1));

        NDArray sum = Stats.cumsum(array, 1);
        assertEquals(DType.i64, sum.getDType());
        assertArrayEquals(new long[]{large, large * 2 + 1, large * 3 + 3, large + 1, 2 * large + 5, 3 * large + 14},
            new long[]{sum.getLong(0, 0), sum.getLong(0, 1), sum.getLong(0, 2),
                sum.getLong(1, 0), sum.getLong(1, 1), sum.getLong(1, 2)});

        NDArray diff = Stats.diff(array, 1, 1);
        assertEquals(DType.i64, diff.getDType());
        assertArrayEquals(new long[]{1, 1, 3, 5},
            new long[]{diff.getLong(0, 0), diff.getLong(0, 1), diff.getLong(1, 0), diff.getLong(1, 1)});

        NDArray productInput = JNum.from(new long[]{2, 3, 4}, 3);
        NDArray product = Stats.cumprod(productInput);
        assertArrayEquals(new long[]{2, 6, 24},
            new long[]{product.getLong(0), product.getLong(1), product.getLong(2)});

        assertEquals(DType.f64, Stats.mean(array, 1).getDType());
        assertTrue(Double.isFinite(Stats.mean(array)));

        NDArray diagonal = JNum.from(new long[]{large, 2, 3, large + 1}, 2, 2);
        assertEquals((double) large + (double) (large + 1), diagonal.trace());
    }

    // 67 elements run each SIMD kernel's 2x-unrolled loop, single-vector loop and scalar tail
    // for both 4-lane (AVX2) and 8-lane (AVX-512) long species.
    private static final int SIMD_SIZE = 67;

    private static long[] sample(int size, long seed) {
        long[] values = new long[size];
        for (int i = 0; i < size; i++) {
            values[i] = (i % 2 == 0 ? 1 : -1) * (9_007_199_254_740_993L / (i + 1)) + seed * i;
        }
        return values;
    }

    private static long[] flat(NDArray array) {
        long[] values = new long[(int) array.getSize()];
        for (int i = 0; i < values.length; i++) values[i] = array.getFlatLong(i);
        return values;
    }

    private static long[] combine(long[] x, long[] y, LongBinaryOperator op) {
        long[] values = new long[x.length];
        for (int i = 0; i < x.length; i++) values[i] = op.applyAsLong(x[i], y[i]);
        return values;
    }

    private static long[] map(long[] x, LongUnaryOperator op) {
        long[] values = new long[x.length];
        for (int i = 0; i < x.length; i++) values[i] = op.applyAsLong(x[i]);
        return values;
    }

    @Test
    void elementwiseKernelsMatchScalarReferenceAcrossSimdLoopsAndTail() {
        long[] x = sample(SIMD_SIZE, 7);
        long[] y = new long[SIMD_SIZE];
        for (int i = 0; i < SIMD_SIZE; i++) y[i] = (i % 3 == 0 ? -1 : 1) * (i % 11 + 1);
        x[3] = Long.MIN_VALUE;
        x[SIMD_SIZE - 1] = Long.MIN_VALUE;
        NDArray a = JNum.from(x, SIMD_SIZE);
        NDArray b = JNum.from(y, SIMD_SIZE);

        assertArrayEquals(combine(x, y, (p, q) -> p + q), flat(a.add(b)));
        assertArrayEquals(combine(x, y, (p, q) -> p - q), flat(a.sub(b)));
        assertArrayEquals(combine(x, y, (p, q) -> p * q), flat(a.mul(b)));
        assertArrayEquals(combine(x, y, (p, q) -> p / q), flat(a.div(b)));
        assertArrayEquals(combine(x, y, Math::max), flat(a.maximum(b)));
        assertArrayEquals(combine(x, y, Math::min), flat(a.minimum(b)));

        assertArrayEquals(map(x, v -> v + 5), flat(a.add(5L)));
        assertArrayEquals(map(x, v -> v - 5), flat(a.sub(5L)));
        assertArrayEquals(map(x, v -> v * -3), flat(a.mul(-3L)));
        assertArrayEquals(map(x, v -> v / 3), flat(a.div(3L)));
        assertArrayEquals(map(x, v -> Math.max(v, 0)), flat(a.maximum(0L)));
        assertArrayEquals(map(x, v -> Math.min(v, 0)), flat(a.minimum(0L)));
        assertArrayEquals(map(x, Math::abs), flat(a.abs()));
    }

    @Test
    void elementwiseKernelsHandleStridedViews() {
        long[] x = Arrays.copyOf(sample(SIMD_SIZE, 11), 63);
        NDArray transposed = JNum.from(x, 7, 9).transpose();

        long[] logical = new long[63];
        for (int r = 0; r < 9; r++) {
            for (int c = 0; c < 7; c++) logical[r * 7 + c] = x[c * 9 + r];
        }

        assertArrayEquals(map(logical, v -> v * 3), flat(transposed.mul(3L)));
        assertArrayEquals(map(logical, v -> v + v), flat(transposed.add(transposed)));
        assertArrayEquals(map(logical, Math::abs), flat(transposed.abs()));
        assertArrayEquals(map(logical, v -> Math.max(v, 1)), flat(transposed.maximum(1L)));
    }

    @Test
    void reductionKernelsMatchScalarReference() {
        long[] x = sample(SIMD_SIZE, 13);
        x[5] = Long.MAX_VALUE;
        x[SIMD_SIZE - 2] = Long.MIN_VALUE;
        NDArray a = JNum.from(x, SIMD_SIZE);

        long sum = 0;
        for (long v : x) sum += v;
        assertEquals(sum, a.sumLong());
        assertEquals((double) sum, a.sum());
        assertEquals(Long.MAX_VALUE, a.maxLong());
        assertEquals(Long.MIN_VALUE, a.minLong());
        assertEquals((double) Long.MAX_VALUE - (double) Long.MIN_VALUE, Stats.ptp(a));

        // Exact for nearby values beyond 2^53, where (double) max - (double) min would give 0.
        long base = 1L << 60;
        long[] narrow = new long[SIMD_SIZE];
        for (int i = 0; i < SIMD_SIZE; i++) narrow[i] = base + i % 3;
        assertEquals(2.0, Stats.ptp(JNum.from(narrow, SIMD_SIZE)));

        int rows = 3;
        long[] grid = sample(rows * SIMD_SIZE, 3);
        NDArray matrix = JNum.from(grid, rows, SIMD_SIZE);
        NDArray rowSum = matrix.sum(1);
        NDArray rowMax = matrix.max(1);
        NDArray rowMin = matrix.min(1);
        NDArray rowPtp = Stats.ptp(matrix, 1);
        assertEquals(DType.i64, rowPtp.getDType());
        for (int r = 0; r < rows; r++) {
            long expectedSum = 0, expectedMax = Long.MIN_VALUE, expectedMin = Long.MAX_VALUE;
            for (int c = 0; c < SIMD_SIZE; c++) {
                long v = grid[r * SIMD_SIZE + c];
                expectedSum += v;
                expectedMax = Math.max(expectedMax, v);
                expectedMin = Math.min(expectedMin, v);
            }
            assertEquals(expectedSum, rowSum.getLong(r));
            assertEquals(expectedMax, rowMax.getLong(r));
            assertEquals(expectedMin, rowMin.getLong(r));
            assertEquals(expectedMax - expectedMin, rowPtp.getLong(r));
        }

        NDArray columnSum = matrix.sum(0);
        NDArray columnMax = matrix.max(0);
        NDArray columnMin = matrix.min(0);
        for (int c = 0; c < SIMD_SIZE; c++) {
            long expectedSum = 0, expectedMax = Long.MIN_VALUE, expectedMin = Long.MAX_VALUE;
            for (int r = 0; r < rows; r++) {
                long v = grid[r * SIMD_SIZE + c];
                expectedSum += v;
                expectedMax = Math.max(expectedMax, v);
                expectedMin = Math.min(expectedMin, v);
            }
            assertEquals(expectedSum, columnSum.getLong(c));
            assertEquals(expectedMax, columnMax.getLong(c));
            assertEquals(expectedMin, columnMin.getLong(c));
        }
    }

    @Test
    void cumulativeAndDiffKernelsMatchScalarReferenceAlongBothAxes() {
        int rows = 5;
        long[] grid = sample(rows * SIMD_SIZE, 17);
        NDArray matrix = JNum.from(grid, rows, SIMD_SIZE);

        long[] cumsum0 = grid.clone();
        long[] cumprod0 = grid.clone();
        for (int r = 1; r < rows; r++) {
            for (int c = 0; c < SIMD_SIZE; c++) {
                cumsum0[r * SIMD_SIZE + c] += cumsum0[(r - 1) * SIMD_SIZE + c];
                cumprod0[r * SIMD_SIZE + c] *= cumprod0[(r - 1) * SIMD_SIZE + c];
            }
        }
        long[] cumsum1 = grid.clone();
        for (int r = 0; r < rows; r++) {
            for (int c = 1; c < SIMD_SIZE; c++) cumsum1[r * SIMD_SIZE + c] += cumsum1[r * SIMD_SIZE + c - 1];
        }
        long[] cumsumFlat = grid.clone();
        for (int i = 1; i < cumsumFlat.length; i++) cumsumFlat[i] += cumsumFlat[i - 1];

        assertArrayEquals(cumsum0, flat(Stats.cumsum(matrix, 0)));
        assertArrayEquals(cumprod0, flat(Stats.cumprod(matrix, 0)));
        assertArrayEquals(cumsum1, flat(Stats.cumsum(matrix, 1)));
        assertArrayEquals(cumsumFlat, flat(Stats.cumsum(matrix)));

        long[] diff0 = new long[(rows - 1) * SIMD_SIZE];
        for (int r = 0; r < rows - 1; r++) {
            for (int c = 0; c < SIMD_SIZE; c++) {
                diff0[r * SIMD_SIZE + c] = grid[(r + 1) * SIMD_SIZE + c] - grid[r * SIMD_SIZE + c];
            }
        }
        long[] diff1 = new long[rows * (SIMD_SIZE - 1)];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < SIMD_SIZE - 1; c++) {
                diff1[r * (SIMD_SIZE - 1) + c] = grid[r * SIMD_SIZE + c + 1] - grid[r * SIMD_SIZE + c];
            }
        }
        assertArrayEquals(diff0, flat(Stats.diff(matrix, 1, 0)));
        assertArrayEquals(diff1, flat(Stats.diff(matrix, 1, 1)));
    }

    @Test
    void dotAndMatmulMatchScalarReference() {
        long[] x = new long[SIMD_SIZE];
        long[] y = new long[SIMD_SIZE];
        double expectedDot = 0;
        for (int i = 0; i < SIMD_SIZE; i++) {
            x[i] = i - 30L;
            y[i] = 2L * i + 1;
            expectedDot += (double) (x[i] * y[i]);
        }
        assertEquals(expectedDot, JNum.from(x, SIMD_SIZE).dot(JNum.from(y, SIMD_SIZE)));

        // 9 x 13 @ 13 x 11 takes the direct tiled kernel with a remainder row and masked column tails.
        int n = 9, k = 13, p = 11;
        long[] lhs = new long[n * k];
        long[] rhs = new long[k * p];
        for (int i = 0; i < lhs.length; i++) lhs[i] = (i * 37L % 101) - 50 + (i % 4 == 0 ? 1L << 40 : 0);
        for (int i = 0; i < rhs.length; i++) rhs[i] = (i * 53L % 97) - 48;
        long[] expected = new long[n * p];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < p; j++) {
                long acc = 0;
                for (int t = 0; t < k; t++) acc += lhs[i * k + t] * rhs[t * p + j];
                expected[i * p + j] = acc;
            }
        }
        NDArray left = JNum.from(lhs, n, k);
        assertArrayEquals(expected, flat(left.matmul(JNum.from(rhs, k, p))));

        long[] rhsTransposed = new long[p * k];
        for (int t = 0; t < k; t++) {
            for (int j = 0; j < p; j++) rhsTransposed[j * k + t] = rhs[t * p + j];
        }
        assertArrayEquals(expected, flat(left.matmul(JNum.from(rhsTransposed, p, k).transpose())));
    }

    @Test
    void expressionEvaluationVectorLoopMatchesScalarReference() {
        long[] x = sample(SIMD_SIZE, 5);
        long[] y = new long[SIMD_SIZE];
        for (int i = 0; i < SIMD_SIZE; i++) y[i] = (i % 2 == 0 ? 7 : -9) + i;

        NDArray result = JNum.eval("$0 * $1 + $0 - $1 / 3", JNum.from(x, SIMD_SIZE), JNum.from(y, SIMD_SIZE));
        assertEquals(DType.i64, result.getDType());
        assertArrayEquals(combine(x, y, (p, q) -> p * q + p - q / 3), flat(result));
    }
}
