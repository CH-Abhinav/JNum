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
package jnum

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ReductionMethodsTest {

    @Test
    fun `Java reduction methods are directly callable from Kotlin`() {
        val matrix = JNum.from(floatArrayOf(1f, 5f, 2f, 5f, 3f, 4f), 2, 3)
        val rowProducts = matrix.prod(-1, true)
        val rowMaxIndices = matrix.argmax(-1)
        val firstGlobalMaximum = matrix.argmax()
        val rowMinIndices = matrix.argmin(1)

        assertEquals(DType.f32, rowProducts.getDType())
        assertArrayEquals(longArrayOf(2, 1), rowProducts.shape)
        assertEquals(10.0, rowProducts[0, 0], 1e-6)
        assertEquals(60.0, rowProducts[1, 0], 1e-6)

        assertEquals(DType.i64, rowMaxIndices.getDType())
        assertEquals(1L, rowMaxIndices.getLong(0L))
        assertEquals(0L, rowMaxIndices.getLong(1L))
        assertEquals(1L, firstGlobalMaximum.getLong())
        assertEquals(0L, rowMinIndices.getLong(0L))
        assertEquals(1L, rowMinIndices.getLong(1L))
    }
}
