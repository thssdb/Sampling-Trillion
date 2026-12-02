#pragma once
void copy_raw(int fd, const Entry &entry, int prefix_bytes, const Piece *pieces,
              int first, int stop, float *out, Bytes &storage, Counts &io) {
    for (int k = first; k < stop;) {
        unsigned left = pieces[k].first, right = pieces[k].end;
        int next = k + 1;
        while (next < stop && unsigned(pieces[next].first) <= right) {
            right = std::max(right, unsigned(pieces[next].end));
            ++next;
        }
        fetch(fd, entry.offset + prefix_bytes + 4LL * left, 4 * (right-left), storage, io);
        for (; k < next; ++k) {
            const auto &p = pieces[k];
            std::memcpy(out + p.dest, storage.data() + 4 * (p.first-left), 4 * (p.end-p.first));
        }
    }
}
