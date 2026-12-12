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
package jnum.io.internal.safetensors;

import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.Map;
import jnum.NDArray;
import jnum.internal.layout.ShapeUtil;

/**
 * Pure FFM reader for Hugging Face .safetensors files supporting instant zero-copy mmap.
 */
public final class SafetensorsReader {

    private static final ValueLayout.OfLong LE_LONG = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final int COPY_BUFFER_SIZE = 1024 * 1024;
    private static final long MAX_HEADER_LENGTH = 100L * 1024 * 1024;

    private SafetensorsReader() {
        throw new AssertionError("SafetensorsReader cannot be instantiated.");
    }

    public static SafetensorsMetadata readMetadata(Path path) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            return readMetadata(channel, channel.size());
        }
    }

    /**
     * Reads all tensors into independent off-heap MemorySegments allocated in the provided Arena.
     */
    public static Map<String, NDArray> read(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long fileSize = channel.size();
            SafetensorsMetadata metadata = readMetadata(channel, fileSize);
            long dataBufferOffset = 8L + metadata.headerLength();
            Map<String, NDArray> result = new HashMap<>();
            byte[] copyBuffer = new byte[COPY_BUFFER_SIZE];

            for (SafetensorsTensorDesc desc : metadata.tensors().values()) {
                long tensorBytes = desc.byteSize();
                MemorySegment dataSegment = arena.allocate(tensorBytes, 64);
                copyFromFile(channel, tensorFileOffset(desc, dataBufferOffset), dataSegment, tensorBytes, copyBuffer);

                long[] strides = ShapeUtil.calculateDefaultStrides(desc.shape());
                result.put(desc.name(), NDArray.ofRaw(dataSegment, desc.shape(), strides, desc.dtype()));
            }
            return result;
        }
    }

    /**
     * Instant zero-copy memory-mapped load: slices the mapped file segment for all tensors.
     */
    public static Map<String, NDArray> readMmap(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long fileSize = channel.size();
            SafetensorsMetadata metadata = readMetadata(channel, fileSize);
            MemorySegment fileSegment = channel.map(FileChannel.MapMode.READ_ONLY, 0, fileSize, arena);
            long dataBufferOffset = 8L + metadata.headerLength();
            Map<String, NDArray> result = new HashMap<>();

            for (SafetensorsTensorDesc desc : metadata.tensors().values()) {
                MemorySegment tensorSlice = fileSegment.asSlice(tensorFileOffset(desc, dataBufferOffset), desc.byteSize());
                long[] strides = ShapeUtil.calculateDefaultStrides(desc.shape());
                result.put(desc.name(), NDArray.ofRaw(tensorSlice, desc.shape(), strides, desc.dtype()));
            }
            return result;
        }
    }

    /**
     * Reads a single specific tensor by name from the file.
     */
    public static NDArray readSingle(Path path, String tensorName, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long fileSize = channel.size();
            SafetensorsMetadata metadata = readMetadata(channel, fileSize);
            SafetensorsTensorDesc desc = metadata.tensors().get(tensorName);
            if (desc == null) {
                throw new IllegalArgumentException("Tensor '" + tensorName + "' not found in " + path);
            }

            long tensorBytes = desc.byteSize();
            MemorySegment dataSegment = arena.allocate(tensorBytes, 64);
            long dataBufferOffset = 8L + metadata.headerLength();
            byte[] copyBuffer = new byte[(int) Math.min(COPY_BUFFER_SIZE, tensorBytes)];
            copyFromFile(channel, tensorFileOffset(desc, dataBufferOffset), dataSegment, tensorBytes, copyBuffer);

            long[] strides = ShapeUtil.calculateDefaultStrides(desc.shape());
            return NDArray.ofRaw(dataSegment, desc.shape(), strides, desc.dtype());
        }
    }

    private static SafetensorsMetadata readMetadata(FileChannel channel, long fileSize) throws IOException {
        if (fileSize < Long.BYTES) {
            throw new IllegalArgumentException("Invalid Safetensors file: size is less than 8 bytes.");
        }

        ByteBuffer lengthBuffer = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        readFully(channel, lengthBuffer, 0);
        long headerLength = lengthBuffer.flip().getLong();
        if (headerLength <= 0 || headerLength > fileSize - Long.BYTES || headerLength > MAX_HEADER_LENGTH) {
            throw new IllegalArgumentException("Corrupt Safetensors header length: " + headerLength);
        }

        byte[] headerBytes = new byte[(int) headerLength];
        readFully(channel, ByteBuffer.wrap(headerBytes), Long.BYTES);
        SafetensorsMetadata metadata = SafetensorsJsonParser.parse(
                new String(headerBytes, StandardCharsets.UTF_8), headerLength);
        long dataBufferOffset = Long.BYTES + headerLength;
        for (SafetensorsTensorDesc desc : metadata.tensors().values()) {
            tensorFileOffset(desc, dataBufferOffset, fileSize);
        }
        return metadata;
    }

    private static long tensorFileOffset(SafetensorsTensorDesc desc, long dataBufferOffset) {
        if (desc.startOffset() < 0 || desc.endOffset() < desc.startOffset()) {
            throw new IllegalArgumentException("Invalid data offsets for tensor '" + desc.name() + "'.");
        }
        return Math.addExact(dataBufferOffset, desc.startOffset());
    }

    private static long tensorFileOffset(SafetensorsTensorDesc desc, long dataBufferOffset, long fileSize) {
        long fileOffset = tensorFileOffset(desc, dataBufferOffset);
        if (desc.endOffset() > fileSize - dataBufferOffset) {
            throw new IllegalArgumentException("Tensor '" + desc.name() + "' extends beyond the Safetensors file.");
        }
        return fileOffset;
    }

    private static void copyFromFile(FileChannel channel, long fileOffset, MemorySegment target, long byteCount,
            byte[] buffer) throws IOException {
        ByteBuffer byteBuffer = ByteBuffer.wrap(buffer);
        MemorySegment bufferSegment = MemorySegment.ofArray(buffer);
        long copied = 0;
        while (copied < byteCount) {
            int chunkSize = (int) Math.min(buffer.length, byteCount - copied);
            byteBuffer.clear().limit(chunkSize);
            readFully(channel, byteBuffer, fileOffset + copied);
            MemorySegment.copy(bufferSegment, 0, target, copied, chunkSize);
            copied += chunkSize;
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long fileOffset) throws IOException {
        while (buffer.hasRemaining()) {
            int bytesRead = channel.read(buffer, fileOffset + buffer.position());
            if (bytesRead < 0) {
                throw new EOFException("Unexpected end of Safetensors file.");
            }
        }
    }
}
