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

class ArgMaxTest {

    @Test
    void flattenedArgmaxReturnsFirstIndexAndUsesLongDType() {
        NDArray values = JNum.from(new long[]{5, Long.MAX_VALUE, Long.MAX_VALUE, 4}, 2, 2);
        NDArray result = values.argmax();

        assertArrayEquals(new long[0], result.getShape());
        assertEquals(DType.i64, result.getDType());
        assertEquals(1L, result.getLong());

        NDArray transposed = JNum.from(new int[]{1, 9, 3, 4, 5, 6}, 2, 3).transpose();
        assertEquals(2L, transposed.argmax().getLong());

        NDArray adjacentLongs = JNum.from(new long[]{9_007_199_254_740_993L, 9_007_199_254_740_992L}, 2);
        assertEquals(0L, adjacentLongs.argmax().getLong());
    }

    @Test
    void axisArgmaxSupportsNegativeAxisKeepDimsAndStridedViews() {
        NDArray matrix = JNum.from(new double[]{1, 5, 2, 5, 3, 4}, 2, 3);

        NDArray rows = matrix.argmax(-1);
        NDArray rowsKept = matrix.argmax(-1, true);
        NDArray transposedRows = matrix.transpose().argmax(1);

        assertArrayEquals(new long[]{2}, rows.getShape());
        assertEquals(1L, rows.getLong(0));
        assertEquals(0L, rows.getLong(1));
        assertArrayEquals(new long[]{2, 1}, rowsKept.getShape());
        assertArrayEquals(new long[]{3}, transposedRows.getShape());
        assertEquals(1L, transposedRows.getLong(0));
        assertEquals(0L, transposedRows.getLong(1));
        assertEquals(1L, transposedRows.getLong(2));
    }

    @Test
    void firstNaNWinsAndBoolIsSupported() {
        NDArray values = JNum.from(new float[]{1f, Float.NaN, 99f, Float.NaN}, 2, 2);
        assertEquals(1L, values.argmax().getLong());
        assertEquals(1L, values.argmax(1).getLong(0));
        assertEquals(1L, values.argmax(1).getLong(1));

        NDArray booleans = JNum.from(new boolean[]{false, true, true}, 3);
        assertEquals(1L, booleans.argmax().getLong());
    }

    @Test
    void emptyInputAndEmptyReductionAxisAreRejected() {
        NDArray empty = JNum.zeros(DType.f32, 0);
        NDArray emptySlices = JNum.zeros(DType.f32, 0, 0);

        assertThrows(IllegalArgumentException.class, empty::argmax);
        assertThrows(IllegalArgumentException.class, () -> emptySlices.argmax(0));
        assertThrows(IllegalArgumentException.class, () -> emptySlices.argmax(1));
    }

    @Test
    void singletonAxisProducesScalarOrRetainedDimension() {
        NDArray singleton = JNum.from(new int[]{42}, 1);
        assertArrayEquals(new long[0], singleton.argmax(0).getShape());
        assertEquals(0L, singleton.argmax(0).getLong());
        assertArrayEquals(new long[]{1}, singleton.argmax(-1, true).getShape());
    }

    @Test
    void negativeStrideViewIsRejected() {
        NDArray reversed = JNum.from(new int[]{1, 2, 3}, 3).slice(Slice.step(-1));
        assertThrows(IllegalArgumentException.class, reversed::argmax);
        assertThrows(IllegalArgumentException.class, () -> reversed.argmax(0));
    }
}
