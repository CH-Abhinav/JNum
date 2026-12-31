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
package jnum.internal.ops;

import jnum.DType;
import jnum.JNum;
import jnum.NDArray;
import jnum.internal.kernel.sort.Sort;

public final class SortOps {
    private SortOps() {}

    public static NDArray sort(NDArray a, int axis, boolean indices) {
        int dim = axis < 0 ? axis + a.dim() : axis;
        if (dim < 0 || dim >= a.dim()) {
            throw new IllegalArgumentException("Axis " + axis + " out of bounds for rank " + a.dim());
        }
        for (long stride : a.internalStridesUnsafe()) {
            if (stride < 0) throw new IllegalArgumentException("Negative strides are not supported.");
        }
        NDArray result = JNum.zeros(indices ? DType.i64 : a.getDType(), a.getShape());
        if (a.getSize() != 0) Sort.apply(a, dim, result, indices);
        return result;
    }
}
