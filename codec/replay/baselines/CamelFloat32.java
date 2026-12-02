// SPDX-License-Identifier: Apache-2.0
// Binary32 adaptation of the Apache TsFile Camel encoder/decoder.
import org.apache.tsfile.common.bitStream.ByteBufferBackedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import org.apache.tsfile.common.bitStream.BitInputStream;
import org.apache.tsfile.common.bitStream.BitOutputStream;

/** A standalone Camel-style stream for counted segments of IEEE binary32 values. */
final class CamelFloat32 {
    private static final int[] SCALE = {1, 10, 100, 1000, 10000, 100000,
                                        1000000, 10000000, 100000000};
    private static final int MAX_SCALED = 999_999_999;
    private int previousMagnitude;
    private int previousInteger;
    private int leading = 32;
    private int trailing;

    static void encode(float[] segment, ByteArrayOutputStream payload) throws IOException {
        if (segment.length == 0) return;
        var bits = new BitOutputStream(payload);
        var state = new CamelFloat32();
        int first = Float.floatToRawIntBits(segment[0]);
        bits.writeInt(first, 32);
        state.previousMagnitude = first & Integer.MAX_VALUE;
        for (int i = 1; i < segment.length; i++) {
            int word = Float.floatToRawIntBits(segment[i]);
            int magnitude = word & Integer.MAX_VALUE;
            bits.writeBit(word < 0);
            if (!state.writeDecimal(magnitude, bits)) {
                bits.writeBit(false);
                state.writeXor(magnitude ^ state.previousMagnitude, bits);
            }
            state.previousMagnitude = magnitude;
        }
        bits.close();
    }

    private boolean writeDecimal(int magnitude, BitOutputStream bits) throws IOException {
        double value = Float.intBitsToFloat(magnitude);
        if (!(value > 0 && value <= MAX_SCALED)) return false;
        int xorBudget = xorBits(magnitude ^ previousMagnitude);
        // Minimum: two 8-bit varints, a 3-bit precision and a 1-bit prefix flag.
        if (xorBudget <= 20) return false;
        for (int digits = 1; digits < SCALE.length; digits++) {
            int scale = SCALE[digits];
            long candidate = Math.round(value * scale);
            if (candidate > MAX_SCALED) break;
            // Admit a decimal representation only if the decoder returns the same bits.
            if (Float.floatToRawIntBits((float) ((double) candidate / scale)) != magnitude) continue;
            int integer = (int) (candidate / scale);
            int fraction = (int) (candidate % scale);
            // 10^d = 2^d * 5^d. The quotient is the first d binary fraction bits.
            int divisor = scale >>> digits;
            int prefix = fraction / divisor;
            int remainder = fraction % divisor;
            int delta = integer - previousInteger;
            int cost = varIntBits(delta) + 4 + (prefix != 0 ? digits : 0) + varIntBits(remainder);
            if (cost >= xorBudget) return false;
            bits.writeBit(true);
            BitOutputStream.writeVarInt(delta, bits);
            previousInteger = integer;
            bits.writeInt(digits - 1, 3);
            bits.writeBit(prefix != 0);
            if (prefix != 0) bits.writeInt(prefix, digits);
            BitOutputStream.writeVarInt(remainder, bits);
            return true;
        }
        return false;
    }

    private static int varIntBits(int value) {
        int zigzag = (value << 1) ^ (value >> 31);
        int width = Math.max(1, 32 - Integer.numberOfLeadingZeros(zigzag));
        return 8 * ((width + 6) / 7);
    }

    private int xorBits(int xor) {
        if (xor == 0) return 1;
        int nextLeading = Integer.numberOfLeadingZeros(xor);
        int nextTrailing = Integer.numberOfTrailingZeros(xor);
        if (nextLeading >= leading && nextTrailing >= trailing)
            return 2 + 32 - leading - trailing;
        return 12 + 32 - nextLeading - nextTrailing;
    }

    private void writeXor(int xor, BitOutputStream bits) throws IOException {
        bits.writeBit(xor != 0);
        if (xor == 0) return;
        int nextLeading = Integer.numberOfLeadingZeros(xor);
        int nextTrailing = Integer.numberOfTrailingZeros(xor);
        boolean newWindow = nextLeading < leading || nextTrailing < trailing;
        bits.writeBit(newWindow);
        if (newWindow) {
            leading = nextLeading;
            trailing = nextTrailing;
            bits.writeInt(leading, 5);
            bits.writeInt(31 - leading - trailing, 5);
        }
        bits.writeInt(xor >>> trailing, 32 - leading - trailing);
    }

    static void decode(ByteBuffer payload, float[] segment) throws IOException {
        int bytes = payload.remaining();
        if (segment.length == 0) {
            if (bytes != 0) throw new IOException("Unexpected empty segment payload");
            return;
        }
        var stream = new ByteBufferBackedInputStream(payload);
        var bits = new BitInputStream(stream, 8L * bytes);
        var state = new CamelFloat32();
        int first = bits.readInt(32);
        segment[0] = Float.intBitsToFloat(first);
        state.previousMagnitude = first & Integer.MAX_VALUE;
        for (int i = 1; i < segment.length; i++) {
            int sign = bits.readBit() ? Integer.MIN_VALUE : 0;
            int magnitude = bits.readBit() ? state.readDecimal(bits) : state.readXor(bits);
            segment[i] = Float.intBitsToFloat(sign | magnitude);
            state.previousMagnitude = magnitude;
        }
        int padding = bits.availableBits();
        if (padding > 7 || (padding > 0 && bits.readInt(padding) != 0))
            throw new IOException("Invalid Camel-F32 padding");
    }

    private int readDecimal(BitInputStream bits) throws IOException {
        previousInteger += BitInputStream.readVarInt(bits);
        int digits = bits.readInt(3) + 1;
        int scale = SCALE[digits];
        int prefix = bits.readBit() ? bits.readInt(digits) : 0;
        int fraction = prefix * (scale >>> digits) + BitInputStream.readVarInt(bits);
        long scaled = (long) previousInteger * scale + fraction;
        return Float.floatToRawIntBits((float) ((double) scaled / scale));
    }

    private int readXor(BitInputStream bits) throws IOException {
        if (!bits.readBit()) return previousMagnitude;
        if (bits.readBit()) {
            leading = bits.readInt(5);
            int width = bits.readInt(5) + 1;
            trailing = 32 - leading - width;
        }
        if (leading == 32 || trailing < 0) throw new IOException("Invalid XOR window");
        return previousMagnitude ^ (bits.readInt(32 - leading - trailing) << trailing);
    }
}
