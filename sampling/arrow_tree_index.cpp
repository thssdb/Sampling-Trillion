// Per-Arrow-file ordered name index. Source FLOAT values are never copied into the index.
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <algorithm>

namespace {
struct Entry { std::string name; uint32_t row; };
struct ByName {
    using is_transparent = void;
    bool operator()(const Entry& a, const Entry& b) const {
        return a.name == b.name ? a.row < b.row : a.name < b.name;
    }
    bool operator()(const Entry& a, std::string_view b) const { return a.name < b; }
    bool operator()(std::string_view a, const Entry& b) const { return a < b.name; }
};
using Tree = std::set<Entry, ByName>;
struct File { Tree entries; uint32_t eligible; uint32_t added = 0; };
struct Index {
    std::vector<File> files;
    FILE* sink = std::fopen("/dev/null", "wb");
    uint64_t bytes = 0;
    ~Index() { if (sink) std::fclose(sink); }
    void write(const void* ptr, size_t n) {
        if (n && std::fwrite(ptr,1,n,sink)!=n) throw std::runtime_error("Snapshot write failed");
        bytes+=n;
    }
    void u32(uint32_t n) { write(&n,sizeof(n)); }
};
Index ix;
}
extern "C" int add_file(const char* path, uint32_t rows, uint32_t eligible) try {
    if (!ix.sink || (!ix.files.empty() && ix.files.back().eligible!=ix.files.back().added)) return -1;
    ix.files.emplace_back(File{{},eligible});
    auto length=std::strlen(path);
    ix.u32(length); ix.write(path,length); ix.u32(rows); ix.u32(eligible);
    return static_cast<int>(ix.files.size()-1);
} catch (...) { return -1; }
extern "C" int add_chunk(uint32_t file, uint32_t base, uint32_t n, const int32_t* offsets,
                         const char* text, const int64_t* ends, int64_t previous) try {
    auto& f=ix.files.at(file);
    for (uint32_t i=0;i<n;++i) {
        auto end=ends[i];
        if (end>previous) {
            uint32_t len=offsets[i+1]-offsets[i];
            const char* name=len ? text+offsets[i] : "";
            if (!f.entries.insert({std::string(name,len),base+i}).second) return -1;
            ix.u32(len); ix.write(name,len); ++f.added;
        }
        previous=end;
    }
    return 0;
} catch (...) {return -1;}
extern "C" int64_t resolve(uint32_t file, const char* key, size_t length, uint32_t drawn) try {
    const auto& tree=ix.files.at(file).entries;
    std::string_view name(key,length);
    auto first=tree.lower_bound(name);
    if (first==tree.end() || first->name!=name) return -1;
    if (first->row==drawn) return first->row;
    // A repeated native item_id needs the original row to disambiguate equal keys.
    auto next=std::next(first);
    if (next==tree.end() || next->name!=name) return first->row;
    auto exact=tree.find(Entry{std::string(name),drawn});
    return exact==tree.end() ? -1 : int64_t(exact->row);
} catch (...) {return -1;}
extern "C" uint64_t key_bytes() {
    if ((!ix.files.empty() && ix.files.back().eligible!=ix.files.back().added) || std::fflush(ix.sink))
        return UINT64_MAX;
    return ix.bytes;
}
