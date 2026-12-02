// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace camel_page {

// Read the MSB-first bits emitted by TsFile BitOutputStream, without reading
// past the end of the private value page.
class Bits {
    std::span<const uint8_t> unread;
    uint64_t buffer = 0;
    unsigned available = 0;

public:
    explicit Bits(std::span<const uint8_t> payload) : unread(payload) {}

    uint32_t take(unsigned width) {
        if (available < width) {
            if (unread.size() >= 4) {
                uint32_t next;
                std::memcpy(&next, unread.data(), 4);
                if constexpr (std::endian::native == std::endian::little)
                    next = __builtin_bswap32(next);
                buffer = (buffer << 32) | next;
                available += 32;
                unread = unread.subspan(4);
            } else {
                while (available < width) {
                    if (unread.empty())
                        throw std::runtime_error("Truncated Camel FLOAT32 stream");
                    buffer = (buffer << 8) | unread.front();
                    available += 8;
                    unread = unread.subspan(1);
                }
            }
        }
        available -= width;
        return uint32_t((buffer >> available) & ((uint64_t{1} << width) - 1));
    }

    int32_t varint() {
        uint32_t encoded = 0;
        for (unsigned shift = 0; shift < 32; shift += 7) {
            // Seven payload bits come before the continuation bit.
            uint32_t byte = take(8);
            uint32_t chunk = byte >> 1;
            if (shift == 28 && chunk > 15)
                break;
            encoded |= chunk << shift;
            if (!(byte & 1))
                return std::bit_cast<int32_t>((encoded >> 1) ^ (0u - (encoded & 1u)));
        }
        throw std::runtime_error("Invalid Camel variable-length integer");
    }

    void finish() {
        if (!unread.empty() || available > 7 || (available && take(available) != 0))
            throw std::runtime_error("Invalid Camel FLOAT32 padding");
    }
};

// A page is one counted CamelFloat32.encode stream. The first word starts
// both the page and its predictor state. Each later word carries its sign and
// either an exact decimal representation or the XOR of successive magnitudes.
inline void decode_prefix(std::span<const uint8_t> payload, std::span<uint32_t> words,
                          std::size_t pageRows) {
    if (words.size() > pageRows)
        throw std::runtime_error("Camel prefix exceeds page length");
    Bits bits(payload);
    if (words.empty()) {
        if (!pageRows) bits.finish();
        return;
    }
    constexpr std::array<int32_t, 9> scales = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000
    };
    words.front() = bits.take(32);
    uint32_t magnitude = words.front() & 0x7fffffff;
    unsigned xorWidth = 0, trailing = 0;
    int64_t integer = 0;
    for (auto& word : words.subspan(1)) {
        uint32_t sign = bits.take(1) << 31;
        if (bits.take(1)) {
            integer += bits.varint();
            unsigned digits = bits.take(3) + 1;
            int32_t scale = scales[digits];
            uint32_t prefix = bits.take(1) ? bits.take(digits) : 0;
            int32_t divisor = scale >> digits;
            int32_t remainder = bits.varint();
            if (integer < 0 || integer > 999999999 || remainder < 0 || remainder >= divisor)
                throw std::runtime_error("Invalid Camel decimal fields");
            int64_t scaled = integer * scale + int64_t(prefix) * divisor + remainder;
            if (scaled > 999999999)
                throw std::runtime_error("Invalid Camel decimal magnitude");
            magnitude = std::bit_cast<uint32_t>(static_cast<float>(static_cast<double>(scaled) / scale));
        } else if (bits.take(1)) {
            if (bits.take(1)) {
                unsigned leading = bits.take(5);
                xorWidth = bits.take(5) + 1;
                if (leading + xorWidth > 32)
                    throw std::runtime_error("Invalid Camel XOR width");
                trailing = 32 - leading - xorWidth;
            }
            if (!xorWidth)
                throw std::runtime_error("Missing Camel XOR window");
            magnitude ^= bits.take(xorWidth) << trailing;
        }
        word = sign | magnitude;
    }
    if (words.size() == pageRows) bits.finish();
}

inline void decode(std::span<const uint8_t> payload, std::span<uint32_t> words) {
    decode_prefix(payload, words, words.size());
}

} // namespace camel_page
