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
package jnum.internal.kernel.arithmetic;

import java.lang.foreign.ValueLayout;
import java.util.function.LongBinaryOperator;
import jnum.NDArray;
import jnum.internal.layout.NDIter;

/** Scalar i64 arithmetic kernels for contiguous and strided arrays. */
public final class LongArithmetic {

    private LongArithmetic() {
        throw new AssertionError("Utility class cannot be instantiated.");
    }

    public static NDArray add(NDArray a, NDArray b, NDArray result) {
        return apply(a, b, result, (x, y) -> x + y);
    }

    public static NDArray subtract(NDArray a, NDArray b, NDArray result) {
        return apply(a, b, result, (x, y) -> x - y);
    }

    public static NDArray multiply(NDArray a, NDArray b, NDArray result) {
        return apply(a, b, result, (x, y) -> x * y);
    }

    public static NDArray divide(NDArray a, NDArray b, NDArray result) {
        return apply(a, b, result, (x, y) -> x / y);
    }

    public static NDArray add(NDArray a, long b, NDArray result) {
        return applyScalar(a, b, result, (x, y) -> x + y);
    }

    public static NDArray subtract(NDArray a, long b, NDArray result) {
        return applyScalar(a, b, result, (x, y) -> x - y);
    }

    public static NDArray multiply(NDArray a, long b, NDArray result) {
        return applyScalar(a, b, result, (x, y) -> x * y);
    }

    public static NDArray divide(NDArray a, long b, NDArray result) {
        return applyScalar(a, b, result, (x, y) -> x / y);
    }

    private static NDArray apply(NDArray a, NDArray b, NDArray result, LongBinaryOperator operation) {
        NDIter iterA = new NDIter(result.internalShapeUnsafe(), a.internalStridesUnsafe());
        NDIter iterB = new NDIter(result.internalShapeUnsafe(), b.internalStridesUnsafe());
        NDIter iterResult = new NDIter(result.internalShapeUnsafe(), result.internalStridesUnsafe());
        while (iterA.hasNext) {
            long valueA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
            long valueB = b.getData().getAtIndex(ValueLayout.JAVA_LONG, iterB.offset);
            result.getData().setAtIndex(ValueLayout.JAVA_LONG, iterResult.offset, operation.applyAsLong(valueA, valueB));
            iterA.next();
            iterB.next();
            iterResult.next();
        }
        return result;
    }

    private static NDArray applyScalar(NDArray a, long b, NDArray result, LongBinaryOperator operation) {
        NDIter iterA = new NDIter(result.internalShapeUnsafe(), a.internalStridesUnsafe());
        NDIter iterResult = new NDIter(result.internalShapeUnsafe(), result.internalStridesUnsafe());
        while (iterA.hasNext) {
            long valueA = a.getData().getAtIndex(ValueLayout.JAVA_LONG, iterA.offset);
            result.getData().setAtIndex(ValueLayout.JAVA_LONG, iterResult.offset, operation.applyAsLong(valueA, b));
            iterA.next();
            iterResult.next();
        }
        return result;
    }
}
