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
package jnum.internal.kernel.sort;

import jnum.DType;

import java.lang.foreign.MemorySegment;

import static java.lang.foreign.ValueLayout.*;

final class ArgSort {
    private ArgSort() {}

    // Stable bottom-up merge of slice-local indices. Both buffers are reused across slices.
    static MemorySegment order(MemorySegment data, DType type, long base, long step, long n,
                               MemorySegment order, MemorySegment scratch) {
        for (long i = 0; i < n; i++) order.setAtIndex(JAVA_LONG, i, i);
        for (long width = 1; width < n; width *= 2) {
            for (long start = 0; start < n; start += 2 * width) {
                long mid = Math.min(start + width, n);
                long end = Math.min(mid + width, n);
                long left = start, right = mid;
                for (long i = start; i < end; i++) {
                    boolean takeLeft = right == end || (left < mid && compare(data, type,
                            base + order.getAtIndex(JAVA_LONG, left) * step,
                            base + order.getAtIndex(JAVA_LONG, right) * step) <= 0);
                    scratch.setAtIndex(JAVA_LONG, i, order.getAtIndex(JAVA_LONG, takeLeft ? left++ : right++));
                }
            }
            MemorySegment swap = order;
            order = scratch;
            scratch = swap;
        }
        return order;
    }

    private static int compare(MemorySegment data, DType type, long a, long b) {
        return switch (type) {
            case i32 -> Integer.compare(data.getAtIndex(JAVA_INT, a), data.getAtIndex(JAVA_INT, b));
            case i64 -> Long.compare(data.getAtIndex(JAVA_LONG, a), data.getAtIndex(JAVA_LONG, b));
            case f32 -> Float.compare(data.getAtIndex(JAVA_FLOAT, a), data.getAtIndex(JAVA_FLOAT, b));
            case f64 -> Double.compare(data.getAtIndex(JAVA_DOUBLE, a), data.getAtIndex(JAVA_DOUBLE, b));
            case bool -> Byte.compare(data.getAtIndex(JAVA_BYTE, a), data.getAtIndex(JAVA_BYTE, b));
        };
    }
}
