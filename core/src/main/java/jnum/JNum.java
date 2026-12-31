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

import jnum.internal.eval.EvalEngine;
import jnum.internal.memory.Allocator;
import jnum.internal.layout.ShapeUtil;
import jnum.internal.ops.TrigOps;
import jnum.internal.ops.UnaryOps;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;

/**
 * The primary public facade and factory class for the JNum library.
 *
 * <p>Provides factory methods to create, initialize, and allocate multidimensional
 * {@link NDArray} tensors (e.g., {@code zeros}, {@code ones}, {@code rand}, {@code arange},
 * {@code eye}), bridge native Java primitive arrays into tensors, evaluate symbolic expressions,
 * and perform vectorized element-wise mathematical operations (e.g., trigonometric, exponential,
 * and logarithmic functions).</p>
 *
 * <p>Tensors created without an explicit {@link Arena} use {@link Arena#ofAuto()}, whose
 * memory is reclaimed automatically by the garbage collector.</p>
 */
public class JNum {

    /**
     * Private constructor to prevent instantiation of this static utility class.
     *
     * @throws AssertionError if instantiated
     */
    private JNum(){
        throw new AssertionError("JNum facade cannot be instantiated.");
    }

    /**
     * Creates an array of the specified shape filled with zeros, using {@link DType#f32}
     * and automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param shape dimensions of the array
     * @return a zero-initialized {@link NDArray}
     */
    public static NDArray zeros(long... shape){
        return zeros(Arena.ofAuto(),DType.f32,shape);
    }

    /**
     * Creates an array of the specified shape filled with zeros in the given {@link Arena},
     * defaulting to {@link DType#f32}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param shape dimensions of the array
     * @return a zero-initialized {@link NDArray}
     */
    public static NDArray zeros(Arena arena,long... shape){
        return zeros(arena,DType.f32, shape);
    }

    /**
     * Creates an array of the specified shape and {@link DType} filled with zeros,
     * using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return a zero-initialized {@link NDArray}
     */
    public static NDArray zeros(DType dType,long... shape){
        return zeros(Arena.ofAuto(),dType,shape);
    }

    /**
     * Creates an array of the specified shape and {@link DType} filled with zeros,
     * allocated in the specified {@link Arena} with 64-byte alignment for SIMD performance.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return a zero-initialized {@link NDArray}
     */
    public static NDArray zeros(Arena arena,DType dType,long... shape){
        return Allocator.zeros(arena, dType, shape);
    }

    //TODO : ones method is using naive loops. need to optimise later

    /**
     * Creates an array of the specified shape filled with ones (1.0f),
     * using {@link DType#f32} and {@link Arena#ofAuto()}.
     *
     * @param shape dimensions of the array
     * @return an {@link NDArray} filled with ones
     */
    public static NDArray ones(long... shape){
        return ones(Arena.ofAuto(),DType.f32,shape);
    }

    /**
     * Creates an array of the specified shape and {@link DType} filled with ones,
     * using {@link Arena#ofAuto()}.
     *
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return an {@link NDArray} filled with ones
     */
    public static NDArray ones(DType dType,long... shape){
        return ones(Arena.ofAuto(),dType,shape);
    }

    /**
     * Creates an array of the specified shape filled with ones (1.0f) in the given {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param shape dimensions of the array
     * @return an {@link NDArray} filled with ones
     */
    public static NDArray ones(Arena arena,long...shape){
        return ones(arena,DType.f32, shape);
    }

    /**
     * Creates an array of the specified shape and {@link DType} filled with ones,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return an {@link NDArray} filled with ones
     * @throws UnsupportedOperationException if the data type is not supported
     */
    public static NDArray ones(Arena arena,DType dType,long... shape){
        return Allocator.ones(arena, dType, shape);
    }

    //TODO :- from() method asks for shape when input array is already consisting of shape
    // need to add a method where from() doesn't ask shape

    /**
     * Creates a tensor initialized with elements copied from a {@code float[]} array,
     * using {@link Arena#ofAuto()} and {@link DType#f32}.
     *
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(float[] data, long... shape) {
        return from(Arena.ofAuto(), data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from a {@code float[]} array,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(Arena arena, float[] data, long... shape) {
        return Allocator.from(arena, data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from an {@code int[]} array,
     * using {@link Arena#ofAuto()} and {@link DType#i32}.
     *
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(int[] data, long... shape) {
        return from(Arena.ofAuto(), data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from an {@code int[]} array,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(Arena arena, int[] data, long... shape) {
        return Allocator.from(arena, data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from a {@code long[]} array,
     * using {@link Arena#ofAuto()} and {@link DType#i64}.
     *
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(long[] data, long... shape) {
        return from(Arena.ofAuto(), data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from a {@code long[]} array,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(Arena arena, long[] data, long... shape) {
        return Allocator.from(arena, data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from a {@code double[]} array,
     * using {@link Arena#ofAuto()} and {@link DType#f64}.
     *
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(double[] data, long... shape) {
        return from(Arena.ofAuto(), data, shape);
    }

    /**
     * Creates a tensor initialized with elements copied from a {@code double[]} array,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param data 1D primitive array containing the source elements in row-major order
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} containing the copied data
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(Arena arena, double[] data, long... shape) {
        return Allocator.from(arena, data, shape);
    }

    /**
     * Creates a boolean tensor initialized with elements converted from a {@code boolean[]} array,
     * using {@link Arena#ofAuto()} and {@link DType#bool}.
     *
     * @param data 1D primitive array containing boolean flags
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} of {@link DType#bool} where true is 1 and false is 0
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(boolean[] data, long... shape) {
        return from(Arena.ofAuto(), data, shape);
    }

    /**
     * Creates a boolean tensor initialized with elements converted from a {@code boolean[]} array,
     * allocated in the specified {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param data 1D primitive array containing boolean flags
     * @param shape dimensions of the resulting tensor
     * @return an {@link NDArray} of {@link DType#bool} where true is 1 and false is 0
     * @throws IllegalArgumentException if the total capacity dictated by {@code shape} does not match {@code data.length}
     */
    public static NDArray from(Arena arena, boolean[] data, long... shape) {
        return Allocator.from(arena, data, shape);
    }

    //TODO: should we add more rand() methods?
    //TODO: no randi() for in place random values should we add that later?

    /**
     * Creates an array with uniformly distributed pseudo-random values using {@link ThreadLocalRandom} in the range {@code [0.0, 1.0)},
     * defaulting to {@link DType#f32} and {@link Arena#ofAuto()}.
     *
     * @param shape dimensions of the array
     * @return a randomly populated {@link NDArray}
     */
    public static NDArray rand(long... shape){
        return rand(Arena.ofAuto(), DType.f32, shape);
    }

    /**
     * Creates an array with pseudo-random values using {@link ThreadLocalRandom} for the specified {@link DType},
     * using {@link Arena#ofAuto()}.
     *
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return a randomly populated {@link NDArray}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(DType dType,long... shape){
        return rand(Arena.ofAuto(), dType, shape);
    }

    public static NDArray rand(Arena arena, long... shape){
        return rand(arena, DType.f32, shape);
    }

    /**
     * Creates an array with pseudo-random values using {@link ThreadLocalRandom} for the specified {@link DType}
     * in the given {@link Arena}.
     *
     * @param arena memory arena governing the lifecycle of the tensor
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return a randomly populated {@link NDArray}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(Arena arena, DType dType, long... shape){
        return Allocator.rand(arena, dType, shape);
    }

    public static NDArray rand(Arena arena, int max, DType dType, long... shape){
        return Allocator.rand(arena, max, dType, shape);
    }

    public static NDArray rand(Arena arena, float max, DType dType, long... shape){
        return Allocator.rand(arena, max, dType, shape);
    }

    public static NDArray rand(Arena arena, double max, DType dType, long... shape){
        return Allocator.rand(arena, max, dType, shape);
    }

    public static NDArray rand(Arena arena, int min, int max, DType dType, long... shape){
        return Allocator.rand(arena, min, max, dType, shape);
    }

    public static NDArray rand(Arena arena, float min, float max, DType dType, long... shape){
        return Allocator.rand(arena, min, max, dType, shape);
    }

    public static NDArray rand(Arena arena, double min, double max, DType dType, long... shape){
        return Allocator.rand(arena, min, max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random values using {@link ThreadLocalRandom} in the half-open interval {@code [0, max)}.
     *
     * @param max upper bound (exclusive)
     * @param dType data type of the elements
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random values
     * @throws UnsupportedOperationException if {@code dType} does not support bounded random generation
     */
    public static NDArray rand(int max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random floating-point values using {@link ThreadLocalRandom} in the half-open interval {@code [0.0f, max)}.
     *
     * @param max upper bound (exclusive)
     * @param dType target data type (must be {@link DType#f32} or {@link DType#f64})
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random floats
     * @throws IllegalArgumentException if {@code dType} is {@link DType#i32}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(float max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random double values using {@link ThreadLocalRandom} in the half-open interval {@code [0.0, max)}.
     *
     * @param max upper bound (exclusive)
     * @param dType target data type (must be {@link DType#f64})
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random doubles
     * @throws IllegalArgumentException if {@code dType} is not {@link DType#f64}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(double max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random values using {@link ThreadLocalRandom} within the range {@code [min, max)}.
     *
     * @param min lower bound (inclusive)
     * @param max upper bound (exclusive)
     * @param dType target data type
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random values
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(int min,int max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), min, max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random floating-point values using {@link ThreadLocalRandom} within {@code [min, max)}.
     *
     * @param min lower bound (inclusive)
     * @param max upper bound (exclusive)
     * @param dType target data type (must be {@link DType#f32} or {@link DType#f64})
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random values
     * @throws IllegalArgumentException if {@code dType} is {@link DType#i32}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(float min,float max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), min, max, dType, shape);
    }

    /**
     * Creates an array of pseudo-random double-precision values using {@link ThreadLocalRandom} within {@code [min, max)}.
     *
     * @param min lower bound (inclusive)
     * @param max upper bound (exclusive)
     * @param dType target data type (must be {@link DType#f64})
     * @param shape dimensions of the array
     * @return an {@link NDArray} populated with random values
     * @throws IllegalArgumentException if {@code dType} is not {@link DType#f64}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray rand(double min,double max,DType dType,long... shape){
        return Allocator.rand(Arena.ofAuto(), min, max, dType, shape);
    }

    /**
     * Creates a 1D array containing evenly spaced values within the half-open interval {@code [0, stop)}
     * with a step of {@code 1.0}, defaulting to {@link DType#f32}.
     *
     * @param stop the exclusive upper bound
     * @return a 1D {@link NDArray} sequence
     */
    public static NDArray arange(double stop) {
        return arange(0.0, stop, 1.0, DType.f32, Arena.ofAuto());
    }

    /**
     * Creates a 1D array containing evenly spaced values within the half-open interval {@code [start, stop)}
     * with a step of {@code 1.0}, defaulting to {@link DType#f32}.
     *
     * @param start the inclusive lower bound
     * @param stop the exclusive upper bound
     * @return a 1D {@link NDArray} sequence
     */
    public static NDArray arange(double start, double stop) {
        return arange(start, stop, 1.0, DType.f32, Arena.ofAuto());
    }

    /**
     * Creates a 1D array containing evenly spaced values within {@code [start, stop)} with the specified step,
     * defaulting to {@link DType#f32}.
     *
     * @param start the inclusive lower bound
     * @param stop the exclusive upper bound
     * @param step the spacing between consecutive values
     * @return a 1D {@link NDArray} sequence
     */
    public static NDArray arange(double start, double stop, double step) {
        return arange(start, stop, step, DType.f32, Arena.ofAuto());
    }

    /**
     * Creates a 1D array with values from {@code start} to {@code stop} spaced by {@code step},
     * cast to the specified {@link DType} and allocated in the given {@link Arena}.
     *
     * @param start the inclusive lower bound
     * @param stop the exclusive upper bound
     * @param step the non-zero distance between consecutive values
     * @param dType target numeric data type (must not be {@link DType#bool})
     * @param arena memory arena governing the lifecycle of the tensor
     * @return a 1D {@link NDArray} sequence
     * @throws IllegalArgumentException if {@code step == 0} or if {@code dType} is {@link DType#bool}
     * @throws UnsupportedOperationException if {@code dType} is unsupported
     */
    public static NDArray arange(double start, double stop, double step, DType dType, Arena arena) {
        return Allocator.arange(arena, dType, start, stop, step);
    }

    /**
     * Creates a 1D {@link DType#i64} sequence from {@code start} (inclusive) to {@code stop} (exclusive).
     */
    public static NDArray arange(long start, long stop, long step, DType dType) {
        return arange(start, stop, step, dType, Arena.ofAuto());
    }

    /**
     * Creates a 1D {@link DType#i64} sequence without converting bounds through floating point.
     */
    public static NDArray arange(long start, long stop, long step, DType dType, Arena arena) {
        if (dType != DType.i64) {
            throw new IllegalArgumentException("Long arange requires dtype i64.");
        }
        return Allocator.arange(arena, start, stop, step);
    }

    /**
     * Evaluates a mathematical expression string using positional tensor arguments.
     *
     * <p>Positional placeholders (e.g. {@code $0, $1}) refer to the corresponding indices in the {@code variables} array.</p>
     *
     * @param expression mathematical expression to evaluate (e.g., {@code "$0 + $1"})
     * @param variables positional {@link NDArray} operands
     * @return the resulting {@link NDArray} of the evaluation
     * @throws IllegalArgumentException if no variables are provided
     */
    public static NDArray eval(String expression, NDArray... variables) {
        if (variables.length == 0) throw new IllegalArgumentException("No variables provided.");
        return EvalEngine.evaluatePositional(expression, variables);
    }

    public static NDArray eval(Arena arena, String expression, NDArray... variables) {
        if (variables.length == 0) throw new IllegalArgumentException("No variables provided.");
        return EvalEngine.evaluatePositional(arena, expression, variables);
    }

    public static NDArray eval(String expression, Map<String, NDArray> variables) {
        if (variables == null || variables.isEmpty()) throw new IllegalArgumentException("No variables provided.");
        return EvalEngine.evaluateNamed(expression, variables);
    }

    public static NDArray eval(Arena arena, String expression, Map<String, NDArray> variables) {
        if (variables == null || variables.isEmpty()) throw new IllegalArgumentException("No variables provided.");
        return EvalEngine.evaluateNamed(arena, expression, variables);
    }

    /**
     * Creates an {@code n x n} 2D identity matrix, defaulting to {@link DType#f64}.
     *
     * @param n the number of rows and columns
     * @return an {@code n x n} identity matrix
     */
    public static NDArray eye(int n) {
        return eye(Arena.ofAuto(), n, DType.f64);
    }

    public static NDArray eye(Arena arena, int n) {
        return eye(arena, n, DType.f64);
    }

    /**
     * Creates an {@code n x n} 2D identity matrix of the specified {@link DType}.
     *
     * @param n the number of rows and columns
     * @param dtype data type of the matrix elements
     * @return an {@code n x n} identity matrix
     */
    public static NDArray eye(int n, DType dtype) {
        return Allocator.eye(Arena.ofAuto(), dtype, n);
    }

    public static NDArray eye(Arena arena, int n, DType dtype) {
        return Allocator.eye(arena, dtype, n);
    }

    /**
     * Alias for {@link #eye(int, DType)}. Creates an {@code n x n} 2D identity matrix.
     *
     * @param n the number of rows and columns
     * @param dtype data type of the matrix elements
     * @return an {@code n x n} identity matrix
     */
    public static NDArray identity(int n, DType dtype) {
        return eye(n, dtype);
    }

    public static NDArray identity(Arena arena, int n, DType dtype) {
        return eye(arena, n, dtype);
    }

    /** Returns a sorted copy along the last axis. */
    public static NDArray sort(NDArray a) { return a.sort(); }

    /** Returns a stable ascending copy along the given axis. See {@link NDArray#sort(int)}. */
    public static NDArray sort(NDArray a, int axis) { return a.sort(axis); }

    /** Returns the indices that stably sort the last axis. */
    public static NDArray argsort(NDArray a) { return a.argsort(); }

    /** Returns within-axis indices in ascending order. See {@link NDArray#argsort(int)}. */
    public static NDArray argsort(NDArray a, int axis) { return a.argsort(axis); }

    // =========================================================================
    // UNARY AND TRANSCENDENTAL MATHEMATICAL OPERATIONS
    // =========================================================================

    /**
     * Computes the element-wise square root of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing the square root of each element
     */
    public static NDArray sqrt(NDArray a) {
        return UnaryOps.sqrt(a);
    }

    /**
     * Computes the element-wise square root of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing the square roots
     */
    public static NDArray sqrt(NDArray a, NDArray res) {
        return UnaryOps.sqrt(a, res);
    }

    /**
     * Computes the element-wise square root of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing the square roots
     */
    public static NDArray sqrt(NDArray a, Arena arena) {
        return UnaryOps.sqrt(a, arena);
    }

    /**
     * Computes the element-wise absolute value of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing absolute values
     */
    public static NDArray abs(NDArray a) {
        return UnaryOps.abs(a);
    }

    /**
     * Computes the element-wise absolute value of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing absolute values
     */
    public static NDArray abs(NDArray a, NDArray res) {
        return UnaryOps.abs(a, res);
    }

    /**
     * Computes the element-wise absolute value of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing absolute values
     */
    public static NDArray abs(NDArray a, Arena arena) {
        return UnaryOps.abs(a, arena);
    }

    /**
     * Computes the element-wise natural exponential ({@code e^x}) of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing the exponential values
     */
    public static NDArray exp(NDArray a) {
        return UnaryOps.exp(a);
    }

    /**
     * Computes the element-wise natural exponential ({@code e^x}) of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing the exponential values
     */
    public static NDArray exp(NDArray a, NDArray res) {
        return UnaryOps.exp(a, res);
    }

    /**
     * Computes the element-wise natural exponential ({@code e^x}) of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing the exponential values
     */
    public static NDArray exp(NDArray a, Arena arena) {
        return UnaryOps.exp(a, arena);
    }

    /**
     * Computes the element-wise natural logarithm ({@code ln(x)}) of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing the natural logarithms
     */
    public static NDArray log(NDArray a) {
        return UnaryOps.log(a);
    }

    /**
     * Computes the element-wise natural logarithm ({@code ln(x)}) of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing the natural logarithms
     */
    public static NDArray log(NDArray a, NDArray res) {
        return UnaryOps.log(a, res);
    }

    /**
     * Computes the element-wise natural logarithm ({@code ln(x)}) of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing the natural logarithms
     */
    public static NDArray log(NDArray a, Arena arena) {
        return UnaryOps.log(a, arena);
    }

    /**
     * Computes the element-wise base-10 logarithm ({@code log10(x)}) of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing the base-10 logarithms
     */
    public static NDArray log10(NDArray a) {
        return UnaryOps.log10(a);
    }

    /**
     * Computes the element-wise base-10 logarithm ({@code log10(x)}) of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing the base-10 logarithms
     */
    public static NDArray log10(NDArray a, NDArray res) {
        return UnaryOps.log10(a, res);
    }

    /**
     * Computes the element-wise base-10 logarithm ({@code log10(x)}) of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing the base-10 logarithms
     */
    public static NDArray log10(NDArray a, Arena arena) {
        return UnaryOps.log10(a, arena);
    }

    /**
     * Applies the logistic sigmoid activation function {@code 1 / (1 + e^-x)} element-wise to the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing the sigmoid activations
     */
    public static NDArray sigmoid(NDArray a) {
        return UnaryOps.sigmoid(a);
    }

    /**
     * Applies the logistic sigmoid activation function {@code 1 / (1 + e^-x)} element-wise to the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing the sigmoid activations
     */
    public static NDArray sigmoid(NDArray a, NDArray res) {
        return UnaryOps.sigmoid(a, res);
    }

    /**
     * Applies the logistic sigmoid activation function {@code 1 / (1 + e^-x)} element-wise to the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing the sigmoid activations
     */
    public static NDArray sigmoid(NDArray a, Arena arena) {
        return UnaryOps.sigmoid(a, arena);
    }

    // =========================================================================
    // TRIGONOMETRIC AND HYPERBOLIC OPERATIONS
    // =========================================================================

    /**
     * Computes the element-wise trigonometric sine of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing sine values
     */
    public static NDArray sin(NDArray a) {
        return TrigOps.sin(a);
    }

    /**
     * Computes the element-wise trigonometric sine of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing sine values
     */
    public static NDArray sin(NDArray a, NDArray res) {
        return TrigOps.sin(a, res);
    }

    /**
     * Computes the element-wise trigonometric sine of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing sine values
     */
    public static NDArray sin(NDArray a, Arena arena) {
        return TrigOps.sin(a, arena);
    }

    /**
     * Computes the element-wise trigonometric cosine of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing cosine values
     */
    public static NDArray cos(NDArray a) {
        return TrigOps.cos(a);
    }

    /**
     * Computes the element-wise trigonometric cosine of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing cosine values
     */
    public static NDArray cos(NDArray a, NDArray res) {
        return TrigOps.cos(a, res);
    }

    /**
     * Computes the element-wise trigonometric cosine of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing cosine values
     */
    public static NDArray cos(NDArray a, Arena arena) {
        return TrigOps.cos(a, arena);
    }

    /**
     * Computes the element-wise trigonometric tangent of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing tangent values
     */
    public static NDArray tan(NDArray a) {
        return TrigOps.tan(a);
    }

    /**
     * Computes the element-wise trigonometric tangent of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing tangent values
     */
    public static NDArray tan(NDArray a, NDArray res) {
        return TrigOps.tan(a, res);
    }

    /**
     * Computes the element-wise trigonometric tangent of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing tangent values
     */
    public static NDArray tan(NDArray a, Arena arena) {
        return TrigOps.tan(a, arena);
    }

    /**
     * Computes the element-wise hyperbolic sine of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing hyperbolic sine values
     */
    public static NDArray sinh(NDArray a) {
        return TrigOps.sinh(a);
    }

    /**
     * Computes the element-wise hyperbolic sine of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing hyperbolic sine values
     */
    public static NDArray sinh(NDArray a, NDArray res) {
        return TrigOps.sinh(a, res);
    }

    /**
     * Computes the element-wise hyperbolic sine of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing hyperbolic sine values
     */
    public static NDArray sinh(NDArray a, Arena arena) {
        return TrigOps.sinh(a, arena);
    }

    /**
     * Computes the element-wise hyperbolic cosine of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing hyperbolic cosine values
     */
    public static NDArray cosh(NDArray a) {
        return TrigOps.cosh(a);
    }

    /**
     * Computes the element-wise hyperbolic cosine of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing hyperbolic cosine values
     */
    public static NDArray cosh(NDArray a, NDArray res) {
        return TrigOps.cosh(a, res);
    }

    /**
     * Computes the element-wise hyperbolic cosine of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing hyperbolic cosine values
     */
    public static NDArray cosh(NDArray a, Arena arena) {
        return TrigOps.cosh(a, arena);
    }

    /**
     * Computes the element-wise hyperbolic tangent of the given tensor,
     * allocating the result using automatic memory management ({@link Arena#ofAuto()}).
     *
     * @param a the input tensor
     * @return a newly allocated {@link NDArray} containing hyperbolic tangent values
     */
    public static NDArray tanh(NDArray a) {
        return TrigOps.tanh(a);
    }

    /**
     * Computes the element-wise hyperbolic tangent of the given tensor,
     * writing the results into the pre-allocated destination tensor {@code res}.
     *
     * @param a the input tensor
     * @param res destination tensor where results are written
     * @return the destination {@code res} tensor containing hyperbolic tangent values
     */
    public static NDArray tanh(NDArray a, NDArray res) {
        return TrigOps.tanh(a, res);
    }

    /**
     * Computes the element-wise hyperbolic tangent of the given tensor,
     * allocating the result in the specified {@link Arena}.
     *
     * @param a the input tensor
     * @param arena memory arena governing the lifecycle of the result
     * @return a newly allocated {@link NDArray} in the specified arena containing hyperbolic tangent values
     */
    public static NDArray tanh(NDArray a, Arena arena) {
        return TrigOps.tanh(a, arena);
    }

    /**
     * Computes the element-wise arc sine in radians.
     * Values outside [-1, 1] produce NaN.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asin(NDArray a) {
        return TrigOps.asin(a);
    }

    /**
     * Computes {@link #asin(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for negative strides or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asin(NDArray a, NDArray res) {
        return TrigOps.asin(a, res);
    }

    /**
     * Computes {@link #asin(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asin(NDArray a, Arena arena) {
        return TrigOps.asin(a, arena);
    }

    /**
     * Computes the element-wise arc cosine in radians.
     * Values outside [-1, 1] produce NaN.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acos(NDArray a) {
        return TrigOps.acos(a);
    }

    /**
     * Computes {@link #acos(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for negative strides or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acos(NDArray a, NDArray res) {
        return TrigOps.acos(a, res);
    }

    /**
     * Computes {@link #acos(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acos(NDArray a, Arena arena) {
        return TrigOps.acos(a, arena);
    }

    /**
     * Computes the element-wise arc tangent in radians.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan(NDArray a) {
        return TrigOps.atan(a);
    }

    /**
     * Computes {@link #atan(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for negative strides or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan(NDArray a, NDArray res) {
        return TrigOps.atan(a, res);
    }

    /**
     * Computes {@link #atan(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for negative strides
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan(NDArray a, Arena arena) {
        return TrigOps.atan(a, arena);
    }

    /**
     * Computes the element-wise inverse hyperbolic sine.
     * Signed zeros and infinities retain their sign.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asinh(NDArray a) {
        return TrigOps.asinh(a);
    }

    /**
     * Computes {@link #asinh(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for reverse traversal or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asinh(NDArray a, NDArray res) {
        return TrigOps.asinh(a, res);
    }

    /**
     * Computes {@link #asinh(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray asinh(NDArray a, Arena arena) {
        return TrigOps.asinh(a, arena);
    }

    /**
     * Computes the element-wise inverse hyperbolic cosine.
     * Values below 1 produce NaN. The result at 1 is positive zero.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acosh(NDArray a) {
        return TrigOps.acosh(a);
    }

    /**
     * Computes {@link #acosh(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for reverse traversal or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acosh(NDArray a, NDArray res) {
        return TrigOps.acosh(a, res);
    }

    /**
     * Computes {@link #acosh(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray acosh(NDArray a, Arena arena) {
        return TrigOps.acosh(a, arena);
    }

    /**
     * Computes the element-wise inverse hyperbolic tangent.
     * Values outside [-1, 1] produce NaN. At ±1 the result is ±infinity.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atanh(NDArray a) {
        return TrigOps.atanh(a);
    }

    /**
     * Computes {@link #atanh(NDArray)} into an existing tensor.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param res writable output with the input shape and promoted dtype
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for reverse traversal or an incompatible or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atanh(NDArray a, NDArray res) {
        return TrigOps.atanh(a, res);
    }

    /**
     * Computes {@link #atanh(NDArray)} in the supplied arena.
     *
     * @param a numeric tensor (i32 promotes to f32 and i64 to f64)
     * @param arena arena for the result
     * @return a new floating-point tensor with the input shape
     * @throws IllegalArgumentException for reverse traversal
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atanh(NDArray a, Arena arena) {
        return TrigOps.atanh(a, arena);
    }

    /**
     * Computes the polar angle in radians for each broadcast pair (y, x).
     * The signs of both coordinates determine the quadrant.
     *
     * @param y vertical coordinates
     * @param x horizontal coordinates
     * @return a new tensor with the broadcast shape, f64 if either input is f64 or i64, otherwise f32
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         or reverse traversal of a non-empty result
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan2(NDArray y, NDArray x) {
        return TrigOps.atan2(y, x);
    }

    /**
     * Computes {@link #atan2(NDArray, NDArray)} into an existing tensor.
     *
     * @param y vertical coordinates
     * @param x horizontal coordinates
     * @param res writable output with the broadcast shape and result dtype, with distinct
     *            storage for each element
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         reverse traversal of a non-empty result, or a read-only, mismatched or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan2(NDArray y, NDArray x, NDArray res) {
        return TrigOps.atan2(y, x, res);
    }

    /**
     * Computes {@link #atan2(NDArray, NDArray)} in the supplied arena.
     *
     * @param y vertical coordinates
     * @param x horizontal coordinates
     * @param arena arena for the result
     * @return a new floating-point tensor with the broadcast shape
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         or reverse traversal of a non-empty result
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray atan2(NDArray y, NDArray x, Arena arena) {
        return TrigOps.atan2(y, x, arena);
    }

    /**
     * Computes the Euclidean length of each broadcast pair (a, b)
     * without intermediate overflow or underflow from squaring.
     *
     * @param a first leg lengths
     * @param b second leg lengths
     * @return a new tensor with the broadcast shape, f64 if either input is f64 or i64, otherwise f32
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         or reverse traversal of a non-empty result
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray hypot(NDArray a, NDArray b) {
        return TrigOps.hypot(a, b);
    }

    /**
     * Computes {@link #hypot(NDArray, NDArray)} into an existing tensor.
     *
     * @param a first leg lengths
     * @param b second leg lengths
     * @param res writable output with the broadcast shape and result dtype, with distinct
     *            storage for each element
     * @return the supplied output, written in logical element order
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         reverse traversal of a non-empty result, or a read-only, mismatched or broadcast output
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray hypot(NDArray a, NDArray b, NDArray res) {
        return TrigOps.hypot(a, b, res);
    }

    /**
     * Computes {@link #hypot(NDArray, NDArray)} in the supplied arena.
     *
     * @param a first leg lengths
     * @param b second leg lengths
     * @param arena arena for the result
     * @return a new floating-point tensor with the broadcast shape
     * @throws IllegalArgumentException for incompatible shapes, a result too large to address,
     *         or reverse traversal of a non-empty result
     * @throws UnsupportedOperationException for boolean input
     */
    public static NDArray hypot(NDArray a, NDArray b, Arena arena) {
        return TrigOps.hypot(a, b, arena);
    }
}
