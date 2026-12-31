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

import jnum.testutil.StrideFactory;
import org.junit.jupiter.api.Test;

import static java.lang.foreign.ValueLayout.*;
import static org.junit.jupiter.api.Assertions.*;

class SortTest {
    @Test
    void preservesLongPrecisionAndStableTies() {
        long[] values = {Long.MAX_VALUE, 1L << 53, Long.MIN_VALUE, Long.MAX_VALUE - 1, Long.MIN_VALUE};
        NDArray a = JNum.from(values, 5);
        NDArray indices = JNum.argsort(a);
        assertEquals(DType.i64, indices.getDType());
        assertArrayEquals(new long[]{2, 4, 1, 3, 0}, indices.getData().toArray(JAVA_LONG));
        assertArrayEquals(new long[]{Long.MIN_VALUE, Long.MIN_VALUE, 1L << 53, Long.MAX_VALUE - 1, Long.MAX_VALUE},
                JNum.sort(a).getData().toArray(JAVA_LONG));
        assertArrayEquals(values, a.getData().toArray(JAVA_LONG));
    }

    @Test
    void ordersFloatingPointValuesAndKeepsNaNsLast() {
        NDArray a = JNum.from(new double[]{Double.NaN, 0.0, Double.NEGATIVE_INFINITY, -0.0,
                Double.POSITIVE_INFINITY, Double.NaN}, 6);
        assertArrayEquals(new double[]{Double.NEGATIVE_INFINITY, -0.0, 0.0, Double.POSITIVE_INFINITY,
                Double.NaN, Double.NaN}, a.sort().getData().toArray(JAVA_DOUBLE));
        assertArrayEquals(new long[]{2, 3, 1, 4, 0, 5}, a.argsort().getData().toArray(JAVA_LONG));

        NDArray b = JNum.from(new float[]{Float.NaN, 1, -4, 1}, 4);
        assertArrayEquals(new float[]{-4, 1, 1, Float.NaN}, b.sort().getData().toArray(JAVA_FLOAT));
        assertArrayEquals(new long[]{2, 1, 3, 0}, b.argsort().getData().toArray(JAVA_LONG));
    }

    @Test
    void sortsBooleanValues() {
        NDArray a = JNum.from(new boolean[]{true, false, true, false}, 4);
        assertArrayEquals(new byte[]{0, 0, 1, 1}, a.sort().getData().toArray(JAVA_BYTE));
        assertArrayEquals(new long[]{1, 3, 0, 2}, a.argsort().getData().toArray(JAVA_LONG));
    }

    @Test
    void sortsRowsAndColumnsIndependently() {
        NDArray a = JNum.from(new int[]{3, 1, 2, 0, 4, 2}, 2, 3);
        assertArrayEquals(new int[]{1, 2, 3, 0, 2, 4}, a.sort().getData().toArray(JAVA_INT));
        assertArrayEquals(new long[]{1, 2, 0, 0, 2, 1}, a.argsort(-1).getData().toArray(JAVA_LONG));
        NDArray columns = JNum.sort(a, 0);
        assertArrayEquals(new long[]{2, 3}, columns.getShape());
        assertArrayEquals(new int[]{0, 1, 2, 3, 4, 2}, columns.getData().toArray(JAVA_INT));
        assertArrayEquals(new long[]{1, 0, 0, 0, 1, 1}, JNum.argsort(a, -2).getData().toArray(JAVA_LONG));
        assertArrayEquals(new int[]{3, 1, 2, 0, 4, 2}, a.getData().toArray(JAVA_INT));
    }

    @Test
    void usesLogicalIndicesInTransposedAndSteppedViews() {
        NDArray a = JNum.from(new int[]{3, 1, 2, 0, 4, 2}, 2, 3);
        NDArray view = StrideFactory.transposed(a);
        assertArrayEquals(new int[]{0, 3, 1, 4, 2, 2}, view.sort().getData().toArray(JAVA_INT));
        assertArrayEquals(new long[]{1, 0, 0, 1, 0, 1}, view.argsort().getData().toArray(JAVA_LONG));
        NDArray b = StrideFactory.stridedStep(JNum.from(new int[]{5, 9, 2, 8, 4, 7, 1}, 7), 2);
        assertArrayEquals(new int[]{1, 2, 4, 5}, b.sort().getData().toArray(JAVA_INT));
        assertArrayEquals(new long[]{3, 1, 2, 0}, b.argsort().getData().toArray(JAVA_LONG));
    }

    @Test
    void sortsInteriorAxisAndKeepsBroadcastTiesInOrder() {
        NDArray a = JNum.from(new int[]{3, 4, 1, 8, 5, 0, 7, 2}, 2, 2, 2);
        assertArrayEquals(new int[]{1, 4, 3, 8, 5, 0, 7, 2}, a.sort(-2).getData().toArray(JAVA_INT));
        assertArrayEquals(new long[]{1, 0, 0, 1, 0, 0, 1, 1}, a.argsort(1).getData().toArray(JAVA_LONG));
        NDArray broadcast = StrideFactory.broadcast(JNum.from(new int[]{3, 1}, 1, 2), 3, 2);
        assertArrayEquals(new long[]{0, 0, 1, 1, 2, 2}, broadcast.argsort(0).getData().toArray(JAVA_LONG));
        NDArray reversed = StrideFactory.reversed(a, 2);
        assertThrows(IllegalArgumentException.class, reversed::sort);
    }

    @Test
    void handlesEmptyAndSingletonAxesAndChecksBounds() {
        NDArray empty = JNum.zeros(DType.f32, 2, 0, 3);
        assertArrayEquals(empty.getShape(), empty.sort(1).getShape());
        assertEquals(0, empty.argsort(0).getSize());
        NDArray one = JNum.from(new int[]{7}, 1);
        assertArrayEquals(new long[]{0}, one.argsort().getData().toArray(JAVA_LONG));
        one.sort().getData().set(JAVA_INT, 0, 8);
        assertEquals(7, one.getData().get(JAVA_INT, 0));
        assertThrows(IllegalArgumentException.class, () -> one.sort(1));
        assertThrows(IllegalArgumentException.class, () -> one.argsort(-2));
    }
}
