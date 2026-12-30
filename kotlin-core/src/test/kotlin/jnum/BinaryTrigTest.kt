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

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class BinaryTrigTest {
    @Test
    fun binaryFunctionsBroadcastFromKotlin() {
        val y = JNum.from(doubleArrayOf(3.0, -3.0), 2, 1)
        val x = JNum.from(doubleArrayOf(4.0, 0.0), 2)
        assertEquals(-Math.PI / 2, JNum.atan2(y, x)[1, 1], 1e-14)
        assertEquals(5.0, y.hypot(x)[0, 0], 1e-14)
    }
}
