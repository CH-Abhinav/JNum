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
package jnum.internal.kernel.trig;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jnum.DType;
import jnum.NDArray;

import static jnum.internal.Constants.*;

/** Element-wise arc tangent in radians. */
public final class Atan {
    private Atan() {}

    /** TrigOps supplies a shape-checked, non-overlapping floating-point destination. */
    public static void apply(NDArray a, NDArray out) {
        if (!a.isContiguous() || !out.isContiguous()) {
            TrigKernel.strided(a, out, Math::atan);
            return;
        }
        // Keep the operator constant at each vector call site, even in mixed workloads.
        long i = 0;
        if (out.getDType() == DType.f32) {
            boolean integral = a.getDType() == DType.i32;
            long bound = SPECIES_F32.loopBound(a.getSize());
            for (; i < bound; i += VL_F32) {
                long offset = i * BYTES_F32;
                FloatVector x = integral
                        ? (FloatVector) IntVector.fromMemorySegment(SPECIES_F32.withLanes(int.class),
                                a.getData(), offset, NATIVE_ORDER).convert(VectorOperators.I2F, 0)
                        : FloatVector.fromMemorySegment(SPECIES_F32, a.getData(), offset, NATIVE_ORDER);
                x.lanewise(VectorOperators.ATAN).intoMemorySegment(out.getData(), offset, NATIVE_ORDER);
            }
        } else {
            boolean integral = a.getDType() == DType.i64;
            long bound = SPECIES_F64.loopBound(a.getSize());
            for (; i < bound; i += VL_F64) {
                long offset = i * BYTES_F64;
                DoubleVector x = integral
                        ? (DoubleVector) LongVector.fromMemorySegment(SPECIES_F64.withLanes(long.class),
                                a.getData(), offset, NATIVE_ORDER).convert(VectorOperators.L2D, 0)
                        : DoubleVector.fromMemorySegment(SPECIES_F64, a.getData(), offset, NATIVE_ORDER);
                x.lanewise(VectorOperators.ATAN).intoMemorySegment(out.getData(), offset, NATIVE_ORDER);
            }
        }
        TrigKernel.tail(a, out, i, Math::atan);
    }
}
