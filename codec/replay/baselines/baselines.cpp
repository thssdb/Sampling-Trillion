#include "../native_io.hpp"
#include "chimp_page.hpp"
#include "camel_page.hpp"
#include "gorilla_float_decode.hpp"
#include "raw_range.hpp"
#include <fstream>
#include <memory>
extern "C" int LZ4_decompress_safe(const char*,char*,int,int);
#ifdef FAST_PAGE_WITH_FPZIP
#include <fpzip.h>
static void dimensions(FPZ& z,size_t n) {z.type=FPZIP_TYPE_FLOAT; z.prec=0; z.nx=n; z.ny=z.nz=z.nf=1;}
#endif
#ifdef FAST_PAGE_WITH_ALP
void unpack_alp_hits(std::span<const uint8_t>,unsigned,std::span<uint32_t>);
extern "C" int encode_alp_file(const char*,const char*);
#endif

enum Codec { raw=1, gorilla_lz4=3, plain_lz4=4, fpzip_page=9, zstd_page=11, chimp=15, camel=16, alp=17 };

extern "C" int supports_baseline(int c) {
    switch(c) {
        case raw: case gorilla_lz4: case plain_lz4: case zstd_page: case chimp: case camel: return 1;
#ifdef FAST_PAGE_WITH_FPZIP
        case fpzip_page: return 1;
#endif
#ifdef FAST_PAGE_WITH_ALP
        case alp: return 1;
#endif
        default:return 0;
    }
}

extern "C" int encode_comparison_file(int codec,const char* source,const char* output) try {
#ifdef FAST_PAGE_WITH_ALP
    if(codec==alp)return encode_alp_file(source,output);
#endif
    require((codec==fpzip_page || codec==zstd_page || codec==raw) && supports_baseline(codec),"Unsupported body encoder");
    std::ifstream input(source,std::ios::binary);
    std::ofstream dest(output,std::ios::binary);
    auto integer=[&](){uint32_t v;require(bool(input.read(reinterpret_cast<char*>(&v),4)),"Truncated source");return v;};
    auto pages=integer();require(pages>0,"Empty source");
    for(uint32_t i=0;i<pages;++i) {
        uint32_t n=integer(); require(n && n<=4096,"Wrong page size");
        input.seekg(8*n,std::ios::cur);
        std::vector<float> values(n);
        require(bool(input.read(reinterpret_cast<char*>(values.data()),4*n)),"Truncated values");
        Bytes body;
        if(codec==raw) {
            for(unsigned b=0;b<=(n+255)/256;++b)
                page_fast::put(body,uint32_t(4*std::min(n,b*256)));
            page_fast::append(body,values.data(),4*n);
        } else if(codec==zstd_page) {
            body.resize(ZSTD_compressBound(4*n));
            auto size=ZSTD_compress(body.data(),body.size(),values.data(),4*n,0);
            require(!ZSTD_isError(size),"Zstd encoding failed");body.resize(size);
        }
#ifdef FAST_PAGE_WITH_FPZIP
        else {
            body.resize(8*n+1024);
            std::unique_ptr<FPZ,decltype(&fpzip_write_close)> enc(fpzip_write_to_buffer(body.data(),body.size()),fpzip_write_close);
            require(bool(enc),"FPZIP stream setup");dimensions(*enc,n);
            size_t size=fpzip_write(enc.get(),values.data());require(size>0,"FPZIP encode failed");body.resize(size);
        }
#endif
        uint32_t length=body.size();
        dest.write(reinterpret_cast<char*>(&length),4);
        require(bool(dest.write(reinterpret_cast<char*>(body.data()),length)),"Cannot write body");
    }
    require(input.peek()==std::ifstream::traits_type::eof(),"Trailing source values");
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}

extern "C" int read_baseline_ranges(int codec,int fd,int pages,const Entry* entries,const int* lengths,
                                    Piece* pieces,int count,float* out,int output_words,Counts* stats) try {
    require(supports_baseline(codec) && count>0,"Unsupported baseline or empty batch");
    for(int i=0;i<count;++i){
        const auto p=pieces[i];
        require(p.page>=0 && p.page<pages && p.first>=0 && p.end>p.first &&
                p.end<=lengths[p.page] && p.end-p.first<=output_words &&
                p.dest>=0 && p.dest<=output_words-(p.end-p.first),"Invalid batch slice");
    }
    std::sort(pieces,pieces+count,[&](const Piece& a,const Piece& b){
        return a.page==b.page ? a.first<b.first : entries[a.page].offset<entries[b.page].offset;
    });
    Counts io; Bytes data,inflated; std::vector<uint32_t> values;
    for(int i=0;i<count;) {
        const int page=pieces[i].page,n=lengths[page]; const auto& entry=entries[page];
        int stop=i,last=0; unsigned mask=0;
        for(;stop<count && pieces[stop].page==page;++stop){
            last=std::max(last,pieces[stop].end);
            for(int b=pieces[stop].first/1024;b<=(pieces[stop].end-1)/1024;++b)mask|=1u<<b;
        }
        const int prefix=4+(n+7)/8;
        require(n>0 && n<=4096 && entry.bytes>0 && entry.unpacked>prefix && entry.unpacked<160*1024,"Invalid page size");
        if(codec==raw){
            int raw_prefix=prefix+4*((n+255)/256+1);
            require(entry.bytes==raw_prefix+4*n && entry.unpacked==entry.bytes,"Invalid raw extent");
            copy_raw(fd,entry,raw_prefix,pieces,i,stop,out,data,io);i=stop;continue;
        }
        fetch(fd,entry.offset,entry.bytes,data,io);
        if(codec==gorilla_lz4 || codec==plain_lz4){
            inflated.resize(entry.unpacked+8);
            require(LZ4_decompress_safe(reinterpret_cast<const char*>(data.data()),
                        reinterpret_cast<char*>(inflated.data()),entry.bytes,entry.unpacked)==entry.unpacked &&
                    __builtin_bswap32(load<uint32_t>(inflated.data()))==uint32_t(n),"Invalid LZ4 page");
            auto* payload=inflated.data()+prefix;
            for(int k=i;k<stop;++k){
                const auto p=pieces[k];
                if(codec==gorilla_lz4)gorilla(payload,entry.unpacked-prefix,p.first,p.end-p.first,out+p.dest);
                else {
                    require(entry.unpacked==prefix+4*n,"Invalid PLAIN page");
                    for(int r=p.first;r<p.end;++r){
                        auto v=__builtin_bswap32(load<uint32_t>(payload+4*r));std::memcpy(out+p.dest+r-p.first,&v,4);
                    }
                }
            }
        } else {
            require(entry.bytes==entry.unpacked && __builtin_bswap32(load<uint32_t>(data.data()))==uint32_t(n),"Invalid value page");
            auto payload=std::span<const uint8_t>(data).subspan(prefix);
            values.resize(codec==chimp || codec==camel?last:n);
            if(codec==chimp)chimp_page::decode(payload,values);
            else if(codec==camel)camel_page::decode_prefix(payload,values,n);
            else if(codec==zstd_page)require(ZSTD_decompress(values.data(),4*n,payload.data(),payload.size())==size_t(4*n),"Invalid Zstd body");
#ifdef FAST_PAGE_WITH_FPZIP
            else if(codec==fpzip_page) {
                std::unique_ptr<FPZ,decltype(&fpzip_read_close)> dec(fpzip_read_from_buffer(payload.data()),fpzip_read_close);
                require(bool(dec),"FPZIP reader"); dimensions(*dec,n);
                std::vector<float> restored(n);
                require(fpzip_read(dec.get(),restored.data())==payload.size(),"Invalid FPZIP body");
                std::memcpy(values.data(),restored.data(),4*n);
            }
#endif
#ifdef FAST_PAGE_WITH_ALP
            else if(codec==alp)unpack_alp_hits(payload,mask,values);
#endif
            else throw std::runtime_error("Unsupported page codec");
            for(int k=i;k<stop;++k){
                const auto p=pieces[k];
                std::memcpy(out+p.dest,values.data()+p.first,4*(p.end-p.first));
            }
        }
        i=stop;
    }
    *stats=io;return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}

extern "C" int encode_variant_file(int variant,int width,int allowance,const char* source,const char* target) try {
    require(variant>=0 && variant<=4 && width>=1 && width<=4096 && allowance>=0 && allowance<=100,"Invalid encoding parameters");
    std::ifstream in(source,std::ios::binary);
    std::ofstream out(target,std::ios::binary);
    auto word=[&](){uint32_t v;require(bool(in.read(reinterpret_cast<char*>(&v),4)),"Truncated source");return v;};
    auto pages=word();require(pages>0,"Empty fixture");
    for(uint32_t page=0;page<pages;++page) {
        auto n=word();require(n>0 && n<=4096,"Invalid rows");in.seekg(8*n,std::ios::cur);
        std::vector<uint32_t> v(n),verified(n);
        require(bool(in.read(reinterpret_cast<char*>(v.data()),n*4)),"Truncated input");
        auto body=page_fast::encode(v,width,static_cast<page_fast::Ablation>(variant),allowance);
        page_fast::PageView view(body,n,width);
        for(size_t i=0;i<n;i+=width)view.decode_block(i/width,std::span(verified).subspan(i,std::min<size_t>(width,n-i)));
        require(v==verified,"Lossless page verification failed");
        uint32_t size=body.size();out.write(reinterpret_cast<char*>(&size),4);
        require(bool(out.write(reinterpret_cast<char*>(body.data()),size)),"Write failed");
    }
    require(in.peek()==std::ifstream::traits_type::eof(),"Trailing source data");return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\\n",e.what());return -1;}
