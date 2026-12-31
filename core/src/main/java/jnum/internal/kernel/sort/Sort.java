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

import jnum.NDArray;
import jnum.internal.layout.NDIter;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

import static java.lang.foreign.ValueLayout.JAVA_LONG;

public final class Sort {
    private Sort() {}

    public static void apply(NDArray a, int axis, NDArray result, boolean indices) {
        long[] slices = a.getShape();
        long length = slices[axis];
        slices[axis] = 1; // Visit each slice once, at its first element.
        NDIter src = new NDIter(slices, a.internalStridesUnsafe());
        NDIter dst = new NDIter(slices, result.internalStridesUnsafe());
        long inStep = src.strides[axis];
        long outStep = dst.strides[axis];
        long bytes = a.getDType().layout.byteSize();
        MemorySegment input = a.getDataReadOnly();
        MemorySegment output = result.getData();

        try (Arena arena = Arena.ofConfined()) {
            long size = Math.multiplyExact(length, Long.BYTES);
            MemorySegment order = arena.allocate(size, 64);
            MemorySegment scratch = arena.allocate(size, 64);
            while (src.hasNext) {
                MemorySegment sorted = ArgSort.order(input, a.getDType(), src.offset, inStep, length, order, scratch);
                for (long i = 0; i < length; i++) {
                    long index = sorted.getAtIndex(JAVA_LONG, i);
                    long target = dst.offset + i * outStep;
                    if (indices) {
                        output.setAtIndex(JAVA_LONG, target, index);
                    } else {
                        long source = src.offset + index * inStep;
                        MemorySegment.copy(input, source * bytes, output, target * bytes, bytes);
                    }
                }
                src.next();
                dst.next();
            }
        }
    }
}
