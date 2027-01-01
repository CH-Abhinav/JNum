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

import java.util.Arrays;

import org.junit.jupiter.api.Test;

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.Slice;

class ProdTest {

    @Test
    void globalProductPreservesDTypeAndFlattensLogicalViews() {
        NDArray floats = JNum.from(new float[]{1f, 2f, 3f, 4f}, 2, 2).transpose();
        NDArray doubles = JNum.from(new double[]{1.5, 2.0, 4.0}, 3);
        NDArray precise = JNum.from(new double[]{1.0000000001, 1.0000000001}, 2);
        NDArray ints = JNum.from(new int[]{2, 3, 4}, 3);
        NDArray longs = JNum.from(new long[]{2L, 3L, 4L}, 3);

        NDArray floatProduct = floats.prod();
        NDArray doubleProduct = doubles.prod();
        NDArray intProduct = ints.prod();
        NDArray longProduct = longs.prod();

        assertArrayEquals(new long[0], floatProduct.getShape());
        assertEquals(DType.f32, floatProduct.getDType());
        assertEquals(24f, floatProduct.getFloat(), 1e-6f);
        assertEquals(DType.f64, doubleProduct.getDType());
        assertEquals(12.0, doubleProduct.getDouble(), 1e-12);
        assertEquals(1.0000000002, precise.prod().getDouble(), 1e-15);
        assertEquals(DType.i32, intProduct.getDType());
        assertEquals(24.0, intProduct.get());
        assertEquals(DType.i64, longProduct.getDType());
        assertEquals(24L, longProduct.getLong());
    }

    @Test
    void axisProductSupportsNegativeAxisKeepDimsAndStridedViews() {
        NDArray matrix = JNum.from(new int[]{1, 2, 3, 4, 5, 6}, 2, 3);

        NDArray rows = matrix.prod(-1);
        NDArray rowsKept = matrix.prod(-1, true);
        NDArray columns = matrix.prod(0);
        NDArray transposedRows = matrix.transpose().prod(1);

        assertArrayEquals(new long[]{2}, rows.getShape());
        assertEquals(6, rows.getInt(0));
        assertEquals(120, rows.getInt(1));
        assertArrayEquals(new long[]{2, 1}, rowsKept.getShape());
        assertArrayEquals(new long[]{3}, columns.getShape());
        assertEquals(4, columns.getInt(0));
        assertEquals(10, columns.getInt(1));
        assertEquals(18, columns.getInt(2));
        assertArrayEquals(new long[]{3}, transposedRows.getShape());
        assertEquals(4, transposedRows.getInt(0));
        assertEquals(10, transposedRows.getInt(1));
        assertEquals(18, transposedRows.getInt(2));
    }

    @Test
    void emptyProductIsOneAndBooleanIsUnsupported() {
        NDArray empty = JNum.zeros(DType.i32, 0, 2);
        assertEquals(1.0, empty.prod().get());
        NDArray alongEmptyAxis = empty.prod(0);
        assertArrayEquals(new long[]{2}, alongEmptyAxis.getShape());
        assertEquals(1, alongEmptyAxis.getInt(0));
        assertEquals(1, alongEmptyAxis.getInt(1));

        NDArray booleans = JNum.from(new boolean[]{true, false}, 2);
        assertThrows(UnsupportedOperationException.class, booleans::prod);
    }

    @Test
    void singletonAxesAndNaNsHaveStandardReductionSemantics() {
        NDArray singleton = JNum.from(new double[]{-2.5}, 1);
        NDArray scalarProduct = singleton.prod(0);
        assertArrayEquals(new long[0], scalarProduct.getShape());
        assertEquals(-2.5, scalarProduct.getDouble(), 1e-12);

        NDArray values = JNum.from(new double[]{2.0, Double.NaN, 3.0, 4.0}, 2, 2);
        assertTrue(Double.isNaN(values.prod().getDouble()));
        assertTrue(Double.isNaN(values.prod(1).getDouble(0)));
        assertEquals(12.0, values.prod(1).getDouble(1), 1e-12);
    }

    @Test
    void contiguousVectorAndAxisTailsAreIncluded() {
        float[] vectorData = new float[17];
        Arrays.fill(vectorData, 1f);
        vectorData[16] = 2f;
        assertEquals(2f, JNum.from(vectorData, 17).prod().getFloat(), 1e-6f);

        float[] matrixData = new float[34];
        Arrays.fill(matrixData, 1f);
        matrixData[16] = 2f;
        matrixData[33] = 3f;
        NDArray products = JNum.from(matrixData, 2, 17).prod(1);
        assertEquals(2f, products.getFloat(0), 1e-6f);
        assertEquals(3f, products.getFloat(1), 1e-6f);
    }

    @Test
    void floatingVectorProductReplaysSequentiallyWhenVectorLanesOverflow() {
        double[] values = new double[32];
        Arrays.fill(values, 1.0);
        values[0] = 1e200;
        values[1] = 1e-200;
        values[16] = 1e200;
        values[17] = 1e-200;

        assertEquals(1.0, JNum.from(values, values.length).prod().getDouble(), 1e-12);
        assertEquals(1.0, JNum.from(values, 1, 32).prod(1).getDouble(0), 1e-12);
    }

    @Test
    void negativeStrideViewsAreRejected() {
        NDArray reversed = JNum.from(new int[]{1, 2, 3}, 3).slice(Slice.step(-1));
        assertThrows(IllegalArgumentException.class, reversed::prod);
        assertThrows(IllegalArgumentException.class, () -> reversed.prod(0));
    }

    @Test
    void invalidAxisIsRejected() {
        NDArray values = JNum.from(new int[]{1, 2}, 2);
        assertThrows(IllegalArgumentException.class, () -> values.prod(1));
        assertThrows(IllegalArgumentException.class, () -> values.prod(-2));
    }
}
