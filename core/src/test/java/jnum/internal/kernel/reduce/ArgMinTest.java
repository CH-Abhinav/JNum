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
package jnum.internal.kernel.reduce;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.Slice;

class ArgMinTest {

    @Test
    void flattenedArgminReturnsFirstIndexAndUsesLongDType() {
        NDArray values = JNum.from(new long[]{Long.MIN_VALUE, 3, Long.MIN_VALUE, 4}, 2, 2);
        NDArray result = values.argmin();

        assertArrayEquals(new long[0], result.getShape());
        assertEquals(DType.i64, result.getDType());
        assertEquals(0L, result.getLong());

        NDArray adjacentLongs = JNum.from(new long[]{9_007_199_254_740_993L, 9_007_199_254_740_992L}, 2);
        assertEquals(1L, adjacentLongs.argmin().getLong());
    }

    @Test
    void axisArgminSupportsKeepDimsAndFirstTies() {
        NDArray matrix = JNum.from(new int[]{2, -4, 7, 1, -4, 3}, 2, 3);

        NDArray columns = matrix.argmin(0);
        NDArray rowsKept = matrix.argmin(1, true);

        assertArrayEquals(new long[]{3}, columns.getShape());
        assertEquals(1L, columns.getLong(0));
        assertEquals(0L, columns.getLong(1));
        assertEquals(1L, columns.getLong(2));
        assertArrayEquals(new long[]{2, 1}, rowsKept.getShape());
        assertEquals(1L, rowsKept.getLong(0, 0));
        assertEquals(1L, rowsKept.getLong(1, 0));
    }

    @Test
    void firstNaNWinsAndInvalidAxisIsRejected() {
        NDArray values = JNum.from(new double[]{5.0, Double.NaN, -10.0, Double.NaN}, 4);
        assertEquals(1L, values.argmin().getLong());
        assertEquals(1L, values.argmin(-1, true).getLong(0));

        assertThrows(IllegalArgumentException.class, () -> values.argmin(1));
        assertThrows(IllegalArgumentException.class, () -> values.argmin(-5));
    }

    @Test
    void negativeStrideViewIsRejected() {
        NDArray reversed = JNum.from(new int[]{1, 2, 3}, 3).slice(Slice.step(-1));
        assertThrows(IllegalArgumentException.class, reversed::argmin);
        assertThrows(IllegalArgumentException.class, () -> reversed.argmin(0));
    }
}
