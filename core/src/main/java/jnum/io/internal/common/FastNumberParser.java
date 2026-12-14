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
package jnum.io.internal.common;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;

/**
 * High-performance, zero-allocation ASCII byte-to-number parser.
 * Parses doubles, floats, and ints directly from MemorySegments without creating String objects.
 */
public final class FastNumberParser {

    private FastNumberParser() {
        throw new AssertionError("FastNumberParser cannot be instantiated.");
    }

    public static double parseDouble(MemorySegment segment, long start, long end, String naString, double naValue) {
        // 1. Trim leading and trailing whitespace
        while (start < end && isWhitespace(segment.get(ValueLayout.JAVA_BYTE, start))) {
            start++;
        }
        while (end > start && isWhitespace(segment.get(ValueLayout.JAVA_BYTE, end - 1))) {
            end--;
        }

        long len = end - start;
        if (len == 0) return naValue;

        // 2. Check for NA / missing sentinel string
        if (naString != null && matchesString(segment, start, end, naString)) {
            return naValue;
        }

        // 3. Handle sign
        boolean negative = false;
        byte first = segment.get(ValueLayout.JAVA_BYTE, start);
        if (first == '-') {
            negative = true;
            start++;
            len--;
        } else if (first == '+') {
            start++;
            len--;
        }

        if (len == 0) return naValue;

        // 4. Check for special constants (NaN, Inf, Infinity)
        if (matchesIgnoreCase(segment, start, end, "nan")) {
            return Double.NaN;
        }
        if (matchesIgnoreCase(segment, start, end, "inf") || matchesIgnoreCase(segment, start, end, "infinity")) {
            return negative ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
        }

        // 5. Fast integer and fractional parsing
        try {
            long intPart = 0;
            boolean hasDigits = false;
            long i = start;

            while (i < end) {
                byte b = segment.get(ValueLayout.JAVA_BYTE, i);
                if (b >= '0' && b <= '9') {
                    intPart = intPart * 10 + (b - '0');
                    hasDigits = true;
                    i++;
                } else {
                    break;
                }
            }

            double val = intPart;

            // Fractional part
            if (i < end && segment.get(ValueLayout.JAVA_BYTE, i) == '.') {
                i++;
                double factor = 0.1;
                while (i < end) {
                    byte b = segment.get(ValueLayout.JAVA_BYTE, i);
                    if (b >= '0' && b <= '9') {
                        val += (b - '0') * factor;
                        factor *= 0.1;
                        hasDigits = true;
                        i++;
                    } else {
                        break;
                    }
                }
            }

            // Exponent part (e or E)
            if (i < end && (segment.get(ValueLayout.JAVA_BYTE, i) == 'e' || segment.get(ValueLayout.JAVA_BYTE, i) == 'E')) {
                i++;
                boolean expNeg = false;
                if (i < end && segment.get(ValueLayout.JAVA_BYTE, i) == '-') {
                    expNeg = true;
                    i++;
                } else if (i < end && segment.get(ValueLayout.JAVA_BYTE, i) == '+') {
                    i++;
                }
                int exp = 0;
                while (i < end) {
                    byte b = segment.get(ValueLayout.JAVA_BYTE, i);
                    if (b >= '0' && b <= '9') {
                        exp = exp * 10 + (b - '0');
                        i++;
                    } else {
                        break;
                    }
                }
                val *= Math.pow(10, expNeg ? -exp : exp);
            }

            if (!hasDigits) {
                return fallbackParse(segment, start - (negative ? 1 : 0), end, naValue);
            }

            return negative ? -val : val;

        } catch (Exception e) {
            return fallbackParse(segment, start - (negative ? 1 : 0), end, naValue);
        }
    }

    public static long parseLong(MemorySegment segment, long start, long end, String naString, long naValue) {
        while (start < end && isWhitespace(segment.get(ValueLayout.JAVA_BYTE, start))) start++;
        while (end > start && isWhitespace(segment.get(ValueLayout.JAVA_BYTE, end - 1))) end--;
        if (start == end || (naString != null && matchesString(segment, start, end, naString))) return naValue;

        boolean negative = false;
        byte first = segment.get(ValueLayout.JAVA_BYTE, start);
        if (first == '-') {
            negative = true;
            start++;
        } else if (first == '+') {
            start++;
        }
        if (start == end) return fallbackParseLong(segment, start, end, naValue);

        long limit = negative ? Long.MIN_VALUE : -Long.MAX_VALUE;
        long multMin = limit / 10;
        long result = 0;
        for (long i = start; i < end; i++) {
            byte digit = segment.get(ValueLayout.JAVA_BYTE, i);
            if (digit < '0' || digit > '9') return fallbackParseLong(segment, start, end, naValue);
            int value = digit - '0';
            if (result < multMin) return fallbackParseLong(segment, start, end, naValue);
            result *= 10;
            if (result < limit + value) return fallbackParseLong(segment, start, end, naValue);
            result -= value;
        }
        return negative ? result : -result;
    }

    private static double fallbackParse(MemorySegment segment, long start, long end, double naValue) {
        try {
            byte[] bytes = segment.asSlice(start, end - start).toArray(ValueLayout.JAVA_BYTE);
            String str = new String(bytes, StandardCharsets.US_ASCII).trim();
            if (str.isEmpty()) return naValue;
            return Double.parseDouble(str);
        } catch (Exception ignored) {
            return naValue;
        }
    }

    private static long fallbackParseLong(MemorySegment segment, long start, long end, long naValue) {
        try {
            byte[] bytes = segment.asSlice(start, end - start).toArray(ValueLayout.JAVA_BYTE);
            return Long.parseLong(new String(bytes, StandardCharsets.US_ASCII).trim());
        } catch (Exception ignored) {
            return naValue;
        }
    }

    private static boolean isWhitespace(byte b) {
        return b == ' ' || b == '\t' || b == '\r' || b == '\n';
    }

    private static boolean matchesString(MemorySegment segment, long start, long end, String target) {
        if (end - start != target.length()) return false;
        for (int i = 0; i < target.length(); i++) {
            if (segment.get(ValueLayout.JAVA_BYTE, start + i) != (byte) target.charAt(i)) {
                return false;
            }
        }
        return true;
    }

    private static boolean matchesIgnoreCase(MemorySegment segment, long start, long end, String target) {
        if (end - start != target.length()) return false;
        for (int i = 0; i < target.length(); i++) {
            byte b = segment.get(ValueLayout.JAVA_BYTE, start + i);
            char c = target.charAt(i);
            if (Character.toLowerCase((char) b) != Character.toLowerCase(c)) {
                return false;
            }
        }
        return true;
    }
}
