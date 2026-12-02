#pragma once
#include "fast_page.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace dictionary_profile {

// A fixture stores a little-endian page count followed by (rows, timestamps, words).
inline uint32_t read_count(std::istream& input) {
  uint32_t value;
  if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)))
    throw std::runtime_error("Truncated page fixture");
  return value;
}

inline void measure(const char* path, unsigned width) {
  if (width == 0 || width > 4096)
    throw std::runtime_error("Block width must be between 1 and 4096");
  std::ifstream source(path, std::ios::binary);
  if (!source)
    throw std::runtime_error("Cannot open page fixture");
  const uint32_t count = read_count(source);
  if (!count)
    throw std::runtime_error("Empty page fixture");
  std::cout << "page,rows,distinct_words,full_bytes,full_mode,no_dictionary_bytes\n";
  for (uint32_t page = 0; page < count; ++page) {
    const uint32_t rows = read_count(source);
    if (!rows || rows > 4096)
      throw std::runtime_error("Invalid number of values in dense page");
    source.seekg(8 * rows, std::ios::cur);
    std::vector<uint32_t> words(rows);
    if (!source.read(reinterpret_cast<char*>(words.data()), 4 * rows))
      throw std::runtime_error("Truncated value stream");
    const std::unordered_set<uint32_t> distinct(words.begin(), words.end());
    auto full = page_fast::encode(words, width, page_fast::Ablation::full);
    auto fallback = page_fast::encode(words, width, page_fast::Ablation::no_dictionary);
    std::cout << page << ',' << rows << ',' << distinct.size() << ',' << full.size()
              << ',' << static_cast<unsigned>(full[0]) << ',' << fallback.size() << '\n';
  }
  if (source.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("Trailing bytes in page fixture");
  if (!std::cout)
    throw std::runtime_error("Writing page statistics failed");
}
}  // namespace dictionary_profile
