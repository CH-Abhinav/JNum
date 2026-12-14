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
package jnum.internal.eval;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.math.BigDecimal;
import jnum.DType;
import jnum.JNum;
import jnum.NDArray;

/** Evaluates symbolic expressions over i64 tensors. */
public final class LongEval {

    private final LongNode root;

    public LongEval(ASTNode genericTree) {
        this.root = compile(genericTree);
    }

    public NDArray execute(NDArray[] vars) {
        return execute(java.lang.foreign.Arena.ofAuto(), vars);
    }

    public NDArray execute(java.lang.foreign.Arena arena, NDArray[] vars) {
        MemorySegment[] env = new MemorySegment[vars.length];
        for (int i = 0; i < vars.length; i++) env[i] = vars[i].contiguous().getData();

        NDArray result = JNum.zeros(arena, DType.i64, vars[0].getShape());
        MemorySegment destination = result.getData();
        for (long i = 0; i < result.getSize(); i++) {
            long offset = i * Long.BYTES;
            destination.set(ValueLayout.JAVA_LONG, offset, root.evaluate(offset, env));
        }
        return result;
    }

    private LongNode compile(ASTNode node) {
        return switch (node) {
            case ASTNode.Var v -> new VarNode(v.index());
            case ASTNode.Const c -> new ConstNode(toLong(c));
            case ASTNode.Add a -> new AddNode(compile(a.left()), compile(a.right()));
            case ASTNode.Sub s -> new SubNode(compile(s.left()), compile(s.right()));
            case ASTNode.Mul m -> new MulNode(compile(m.left()), compile(m.right()));
            case ASTNode.Div d -> new DivNode(compile(d.left()), compile(d.right()));
            case ASTNode.Fma f -> new FmaNode(compile(f.a()), compile(f.b()), compile(f.c()));
        };
    }

    private static long toLong(ASTNode.Const constant) {
        try {
            return new BigDecimal(constant.literal()).longValueExact();
        } catch (NumberFormatException | ArithmeticException ex) {
            return (long) constant.value();
        }
    }

    private interface LongNode {
        long evaluate(long offset, MemorySegment[] env);
    }

    private record VarNode(int index) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return env[index].get(ValueLayout.JAVA_LONG, offset);
        }
    }

    private record ConstNode(long value) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return value;
        }
    }

    private record AddNode(LongNode left, LongNode right) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return left.evaluate(offset, env) + right.evaluate(offset, env);
        }
    }

    private record SubNode(LongNode left, LongNode right) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return left.evaluate(offset, env) - right.evaluate(offset, env);
        }
    }

    private record MulNode(LongNode left, LongNode right) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return left.evaluate(offset, env) * right.evaluate(offset, env);
        }
    }

    private record DivNode(LongNode left, LongNode right) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return left.evaluate(offset, env) / right.evaluate(offset, env);
        }
    }

    private record FmaNode(LongNode a, LongNode b, LongNode c) implements LongNode {
        public long evaluate(long offset, MemorySegment[] env) {
            return a.evaluate(offset, env) * b.evaluate(offset, env) + c.evaluate(offset, env);
        }
    }
}
