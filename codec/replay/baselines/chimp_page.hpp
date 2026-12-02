// FLOAT32 Chimp stream used by Apache TsFile's SinglePrecisionChimpEncoder.
// Chimp by Panagiotis Liakos, Katia Papakonstantinopoulou and Yannis Kotidis (Apache-2.0).
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace chimp_page {

class BitReader {
    std::span<const uint8_t> bytes_;
    uint64_t bits_ = 0;
    unsigned available_ = 0;

public:
    explicit BitReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

    uint32_t take(unsigned width) {
        if (available_ < width) {
            if (bytes_.size() >= 4) {
                uint32_t next;
                std::memcpy(&next, bytes_.data(), sizeof(next));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                next = __builtin_bswap32(next);
#endif
                bits_ = (bits_ << 32) | next;
                available_ += 32;
                bytes_ = bytes_.subspan(4);
            } else {
                for (uint8_t b : bytes_) {
                    bits_ = (bits_ << 8) | b;
                    available_ += 8;
                }
                bytes_ = {};
                if (available_ < width) throw std::runtime_error("Truncated Chimp payload");
            }
        }
        available_ -= width;
        return uint32_t((bits_ >> available_) & ((uint64_t{1} << width) - 1));
    }
};

// A Chimp stream restarts at the beginning of each value page. Stop after the
// last requested row; the caller can share this prefix between window pieces.
inline void decode(std::span<const uint8_t> input, std::span<uint32_t> output) {
    if (output.empty()) return;
    BitReader bits(input);
    constexpr std::array<unsigned, 8> leading_zeros{0, 8, 12, 16, 18, 20, 22, 24};
    std::array<uint32_t, 64> history{};
    uint32_t word = bits.take(32);
    history[0] = output[0] = word;
    unsigned previous_width = 0;
    for (size_t i = 1; i < output.size(); ++i) {
        unsigned tag = bits.take(2);
        if (tag < 2) {
            unsigned slot = bits.take(6);
            if (slot >= i) throw std::runtime_error("Unused Chimp history slot");
            word = history[slot];
            if (tag == 1) {
                unsigned header = bits.take(8);
                unsigned leading = leading_zeros[header >> 5];
                unsigned width = header & 31;
                if (width == 0) width = 32;
                if (leading + width > 32) throw std::runtime_error("Invalid Chimp XOR width");
                word ^= bits.take(width) << (32 - leading - width);
            }
            previous_width = 0;
        } else {
            if (tag == 3) previous_width = 32 - leading_zeros[bits.take(3)];
            if (!previous_width) throw std::runtime_error("Missing Chimp XOR width");
            word ^= bits.take(previous_width);
        }
        history[i % history.size()] = output[i] = word;
    }
}

}  // namespace chimp_page
