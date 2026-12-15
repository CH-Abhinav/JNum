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
}
