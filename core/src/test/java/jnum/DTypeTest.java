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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.*;

@DisplayName("DType - Enum, Layout & Alignment Tests")
class DTypeTest {

    // =========================================================================
    // 01. Enum Constants & Memory Layout Byte Sizes
    // =========================================================================
    @Test
    @DisplayName("DType constants map to correct foreign memory layouts and byte sizes")
    void enumConstantsHaveCorrectByteSizes() {
        assertEquals(1, DType.bool.layout.byteSize(), "bool byte size must be 1");
        assertEquals(4, DType.i32.layout.byteSize(), "i32 byte size must be 4");
        assertEquals(8, DType.i64.layout.byteSize(), "i64 byte size must be 8");
        assertEquals(4, DType.f32.layout.byteSize(), "f32 byte size must be 4");
        assertEquals(8, DType.f64.layout.byteSize(), "f64 byte size must be 8");
    }

    @Test
    @DisplayName("DType layouts match standard ValueLayout constants")
    void enumLayoutsMatchStandardValueLayouts() {
        assertEquals(ValueLayout.JAVA_BYTE, DType.bool.layout);
        assertEquals(ValueLayout.JAVA_INT, DType.i32.layout);
        assertEquals(ValueLayout.JAVA_LONG, DType.i64.layout);
        assertEquals(ValueLayout.JAVA_FLOAT, DType.f32.layout);
        assertEquals(ValueLayout.JAVA_DOUBLE, DType.f64.layout);
    }

    // =========================================================================
    // 02. Enum Values & String Serialization
    // =========================================================================
    @Test
    @DisplayName("DType values and valueOf work as expected")
    void enumValuesAndValueOf() {
        DType[] expected = {DType.i32, DType.i64, DType.f32, DType.f64, DType.bool};
        assertArrayEquals(expected, DType.values());

        assertEquals(DType.i32, DType.valueOf("i32"));
        assertEquals(DType.i64, DType.valueOf("i64"));
        assertEquals(DType.f32, DType.valueOf("f32"));
        assertEquals(DType.f64, DType.valueOf("f64"));
        assertEquals(DType.bool, DType.valueOf("bool"));
    }

    // =========================================================================
    // 11. Exception Contract
    // =========================================================================
    @Test
    @DisplayName("DType valueOf throws IllegalArgumentException for unknown type")
    void valueOfThrowsForUnknown() {
        assertThrows(IllegalArgumentException.class, () -> DType.valueOf("unknown"));
        assertThrows(NullPointerException.class, () -> DType.valueOf(null));
    }
}
