#pragma once
#include "../fast_page.hpp"
#include <cerrno>
#include <cstdio>
#include <unistd.h>
using Bytes = page_fast::Bytes;
static void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class T> static T load(const void *p) {
  T v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
struct Entry {
  int64_t offset;
  int32_t bytes, unpacked;
};
struct Piece {
  int32_t page, first, end, dest;
};
struct Counts {
  int64_t bytes = 0, calls = 0;
};
static void fetch(int fd, int64_t pos, size_t n, Bytes &data, Counts &counts) {
  data.resize(n);
  size_t done = 0;
  while (done < n) {
    auto got = pread(fd, data.data() + done, n - done, pos + done);
    if (got < 0 && errno == EINTR)
      continue;
    require(got > 0, "incomplete pread");
    done += got;
    counts.bytes += got;
    counts.calls++;
  }
}
