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

import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorSpecies;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.math.BigDecimal;
import java.nio.ByteOrder;
import jnum.NDArray;
import jnum.JNum;
import jnum.DType;

public class LongEval {
    private static final VectorSpecies<Long> SPECIES = LongVector.SPECIES_PREFERRED;
    private static final ByteOrder ORDER = ByteOrder.nativeOrder();

    private final LongNode root;

    public LongEval(ASTNode genericTree) {
        this.root = compile(genericTree);
    }

    public NDArray execute(NDArray[] vars) {
        return execute(java.lang.foreign.Arena.ofAuto(), vars);
    }

    public NDArray execute(java.lang.foreign.Arena arena, NDArray[] vars) {
        MemorySegment[] env = new MemorySegment[vars.length];
        long totalElements = vars[0].getSize();
        for (int i = 0; i < vars.length; i++) env[i] = vars[i].contiguous().getData();

        NDArray result = JNum.zeros(arena, DType.i64, vars[0].getShape());
        MemorySegment dst = result.getData();

        long i = 0, loopBound = SPECIES.loopBound(totalElements);
        for (; i < loopBound; i += SPECIES.length()) {
            long offset = i * Long.BYTES;
            root.evalVec(SPECIES, offset, env).intoMemorySegment(dst, offset, ORDER);
        }
        for (; i < totalElements; i++) {
            long offset = i * Long.BYTES;
            dst.set(ValueLayout.JAVA_LONG, offset, root.evalScalar(offset, env));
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

    // Parse the literal text so integer constants above 2^53 are not rounded through double.
    private static long toLong(ASTNode.Const c) {
        try {
            return new BigDecimal(c.literal()).longValueExact();
        } catch (NumberFormatException | ArithmeticException ex) {
            return (long) c.value();
        }
    }

    interface LongNode {
        LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env);
        long evalScalar(long off, MemorySegment[] env);
    }

    record VarNode(int idx) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return LongVector.fromMemorySegment(s, env[idx], off, ORDER); }
        public long evalScalar(long off, MemorySegment[] env) { return env[idx].get(ValueLayout.JAVA_LONG, off); }
    }
    record ConstNode(long val) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return LongVector.broadcast(s, val); }
        public long evalScalar(long off, MemorySegment[] env) { return val; }
    }
    record AddNode(LongNode l, LongNode r) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return l.evalVec(s, off, env).add(r.evalVec(s, off, env)); }
        public long evalScalar(long off, MemorySegment[] env) { return l.evalScalar(off, env) + r.evalScalar(off, env); }
    }
    record SubNode(LongNode l, LongNode r) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return l.evalVec(s, off, env).sub(r.evalVec(s, off, env)); }
        public long evalScalar(long off, MemorySegment[] env) { return l.evalScalar(off, env) - r.evalScalar(off, env); }
    }
    record MulNode(LongNode l, LongNode r) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return l.evalVec(s, off, env).mul(r.evalVec(s, off, env)); }
        public long evalScalar(long off, MemorySegment[] env) { return l.evalScalar(off, env) * r.evalScalar(off, env); }
    }
    record DivNode(LongNode l, LongNode r) implements LongNode {
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return l.evalVec(s, off, env).div(r.evalVec(s, off, env)); }
        public long evalScalar(long off, MemorySegment[] env) { return l.evalScalar(off, env) / r.evalScalar(off, env); }
    }
    record FmaNode(LongNode a, LongNode b, LongNode c) implements LongNode {
        // LongVector has no fma(), so we do a.mul(b).add(c)
        public LongVector evalVec(VectorSpecies<Long> s, long off, MemorySegment[] env) { return a.evalVec(s, off, env).mul(b.evalVec(s, off, env)).add(c.evalVec(s, off, env)); }
        public long evalScalar(long off, MemorySegment[] env) { return (a.evalScalar(off, env) * b.evalScalar(off, env)) + c.evalScalar(off, env); }
    }
}
