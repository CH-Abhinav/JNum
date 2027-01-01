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

import jnum.NDArray;

/** Index of the first minimum value in a tensor or along one axis. */
public final class ArgMin {

    private ArgMin() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    public static long argmin(NDArray a) {
        return ArgReduce.global(a, false, "argmin");
    }

    public static NDArray argminAxis(NDArray a, int axis, NDArray result) {
        return ArgReduce.axis(a, axis, result, false, "argmin");
    }
}
