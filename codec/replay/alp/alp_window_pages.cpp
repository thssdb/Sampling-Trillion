// TimeBench FLOAT32 page framing around the CWIDA ALP and ALP-RD kernels.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>
#include "alp.hpp"

namespace {
using Bytes=std::vector<uint8_t>;
constexpr size_t V=alp::config::VECTOR_SIZE;
static_assert(V==1024 && std::endian::native==std::endian::little);
template<class T> static void append(Bytes& out,const T* x,size_t n) {
    if(n){
        const auto* p=reinterpret_cast<const uint8_t*>(x);
        out.insert(out.end(),p,p+sizeof(T)*n);
    }
}
template<class T> static void put(Bytes& out,T v){append(out,&v,1);}
struct Reader {
    std::span<const uint8_t> bytes;
    auto take(size_t n) {
        if(n>bytes.size())throw std::runtime_error("Truncated codec image");
        auto s=bytes.first(n);bytes=bytes.subspan(n);return s;
    }
    template<class T> void read(T* dst,size_t n){if(n)std::memcpy(dst,take(sizeof(T)*n).data(),sizeof(T)*n);}
    template<class T> T get(){T x;read(&x,1);return x;}
};
template<class T> using Vec=std::array<T,V>;
struct alignas(64) Workspace {
    Vec<float> input,exceptions,sample,decoded;
    Vec<uint32_t> right,packed32;
    Vec<int32_t> integers,signed_packed;
    Vec<uint16_t> pos,rd_ex,left,packed16;
};
static constexpr uint8_t raw_tag=0, alp_tag=2, rd_tag=3;

template<class T>
static void pack(Bytes& out,T* input,Vec<T>& packed,uint8_t width,T base) {
    ffor::ffor(input,packed.data(),width,&base);
    append(out,reinterpret_cast<uint8_t*>(packed.data()),width*(V/8));
}
template<class T>
static void unpack(Reader& in,Vec<T>& packed,T* output,uint8_t width,T base) {
    if(width>sizeof(T)*8)throw std::runtime_error("Invalid FFOR width");
    in.read(reinterpret_cast<uint8_t*>(packed.data()),width*(V/8));
    unffor::unffor(packed.data(),output,width,&base);
}
static void encode_segment(const std::vector<float>& src,Bytes& out,Workspace& w) {
    alp::state<float> st;
    alp::encoder<float>::init(src.data(),0,src.size(),w.sample.data(),st);
    bool rd=st.scheme==alp::Scheme::ALP_RD;
    put<uint8_t>(out,rd);
    if(rd){
        // init() already sampled this segment; RD only needs to select its dictionary.
        alp::rd_encoder<float>::find_best_dictionary(w.sample.data(),st);
        put(out,st.right_bit_width);put(out,st.left_bit_width);put(out,st.actual_dictionary_size);
        append(out,st.left_parts_dict,st.actual_dictionary_size);
    }
    for(size_t off=0;off<src.size();off+=V) {
        const size_t size=std::min(V,src.size()-off);
        const float* values=src.data()+off;
        // Even a block without exceptions pays for both 1,024-lane packed streams.
        // If their minimum cost exceeds raw already, skip the padded tail entirely.
        if (rd && size < V) {
            const size_t min_encoded = 3 + (V/8)*(st.right_bit_width + st.left_bit_width);
            if (min_encoded > 1 + size*sizeof(float)) {
                put(out,raw_tag);
                append(out,values,size);
                continue;
            }
        }
        if(size<V) {
            std::copy_n(values,size,w.input.data());
            std::fill(w.input.begin()+size,w.input.end(),values[size-1]);
            values=w.input.data();
        }
        const size_t mark=out.size();
        if(rd){
            uint16_t e=0;
            alp::rd_encoder<float>::encode(values,w.rd_ex.data(),w.pos.data(),&e,w.right.data(),w.left.data(),st);
            put(out,rd_tag);put(out,e);
            pack(out,w.right.data(),w.packed32,st.right_bit_width,uint32_t(0));
            pack(out,w.left.data(),w.packed16,st.left_bit_width,uint16_t(0));
            append(out,w.rd_ex.data(),e);append(out,w.pos.data(),e);
        } else {
            uint16_t e=0;uint8_t width=0;int32_t base=0;
            alp::encoder<float>::encode(values,w.exceptions.data(),w.pos.data(),&e,w.integers.data(),st);
            alp::encoder<float>::analyze_ffor(w.integers.data(),width,&base);
            put(out,alp_tag);put(out,st.fac);put(out,st.exp);put(out,width);put(out,base);put(out,e);
            pack(out,w.integers.data(),w.signed_packed,width,base);
            append(out,w.exceptions.data(),e);append(out,w.pos.data(),e);
        }
        // Avoid charging a short final vector for words introduced by padding.
        if(size<V && out.size()-mark>1+size*4) {
            out.resize(mark);put(out,raw_tag);append(out,values,size);
        }
    }
}

static void decode_segment(Reader& in,std::vector<float>& dst,Workspace& w) {
    alp::state<float> st;
    if(in.get<uint8_t>()){
        st.right_bit_width=in.get<uint8_t>();st.left_bit_width=in.get<uint8_t>();
        st.actual_dictionary_size=in.get<uint8_t>();
        if(st.right_bit_width >= 32 || st.left_bit_width > alp::config::MAX_RD_DICT_BIT_WIDTH ||
           st.actual_dictionary_size == 0 || st.actual_dictionary_size>std::size(st.left_parts_dict))throw std::runtime_error("Invalid RD dictionary");
        in.read(st.left_parts_dict,st.actual_dictionary_size);
    }
    for(size_t off=0;off<dst.size();off+=V){
        size_t n=std::min(V,dst.size()-off);
        auto tag=in.get<uint8_t>();
        float* target=n==V?dst.data()+off:w.decoded.data();
        if(tag==raw_tag){in.read(dst.data()+off,n);continue;}
        if(tag==alp_tag) {
            auto fac=in.get<uint8_t>(),exp=in.get<uint8_t>(),width=in.get<uint8_t>();
            if(fac>=std::size(alp::Constants<float>::FACT_ARR) || exp>=std::size(alp::Constants<float>::FRAC_ARR))
                throw std::runtime_error("Invalid ALP scale");
            auto base=in.get<int32_t>();auto e=in.get<uint16_t>();
            if(e>V)throw std::runtime_error("Invalid exception count");
            unpack(in,w.signed_packed,w.integers.data(),width,base);
            in.read(w.exceptions.data(),e);in.read(w.pos.data(),e);
            if(std::any_of(w.pos.begin(),w.pos.begin()+e,[](auto pos){return pos>=V;}))
                throw std::runtime_error("Invalid ALP exception position");
            alp::decoder<float>::decode(w.integers.data(),fac,exp,target);
            alp::decoder<float>::patch_exceptions(target,w.exceptions.data(),w.pos.data(),&e);
        } else if(tag==rd_tag) {
            auto e=in.get<uint16_t>();
            if(e>V)throw std::runtime_error("Invalid RD count");
            unpack(in,w.packed32,w.right.data(),st.right_bit_width,uint32_t(0));
            unpack(in,w.packed16,w.left.data(),st.left_bit_width,uint16_t(0));
            in.read(w.rd_ex.data(),e);in.read(w.pos.data(),e);
            if(std::any_of(w.pos.begin(),w.pos.begin()+e,[](auto pos){return pos>=V;}))
                throw std::runtime_error("Invalid ALP-RD exception position");
            alp::rd_encoder<float>::decode(target,w.right.data(),w.left.data(),w.rd_ex.data(),w.pos.data(),&e,st);
        } else throw std::runtime_error("Invalid block tag");
        if(n<V) std::copy_n(target,n,dst.data()+off);
    }
}

struct Model {
    std::span<const uint8_t> header;
    unsigned right_width=0, left_width=0;
    bool rd=false;
};

Model read_model(Reader& r) {
    auto data=r.bytes;
    Model model;
    if (auto rd=r.get<uint8_t>()) {
        if (rd!=1) throw std::runtime_error("Invalid ALP scheme");
        model.rd=true;
        model.right_width=r.get<uint8_t>();
        model.left_width=r.get<uint8_t>();
        auto count=r.get<uint8_t>();
        if (model.right_width>=32 || model.left_width>alp::config::MAX_RD_DICT_BIT_WIDTH ||
            !count || count>alp::config::MAX_RD_DICTIONARY_SIZE) throw std::runtime_error("Invalid ALP-RD model");
        r.take(2u*count);
    }
    model.header=data.first(data.size()-r.bytes.size());
    return model;
}

// Skip a vector from its native ALP header. No auxiliary offsets are stored or cached.
std::span<const uint8_t> take_vector(Reader& r,const Model& model,size_t rows) {
    auto bytes=r.bytes;
    auto tag=r.get<uint8_t>();
    if (tag==raw_tag) {
        r.take(4*rows);
    } else if (!model.rd && tag==alp_tag) {
        r.take(2); // factor and exponent
        unsigned width=r.get<uint8_t>();
        r.take(sizeof(int32_t)); // FFOR base
        auto exceptions=r.get<uint16_t>();
        if (width>32 || exceptions>V) throw std::runtime_error("Invalid ALP vector");
        r.take((V/8)*width+6*exceptions);
    } else if (model.rd && tag==rd_tag) {
        auto exceptions=r.get<uint16_t>();
        if (model.right_width>32 || model.left_width>16 || exceptions>V)
            throw std::runtime_error("Invalid ALP-RD vector");
        r.take((V/8)*(model.right_width+model.left_width)+4*exceptions);
    } else throw std::runtime_error("Invalid ALP tag");
    return bytes.first(bytes.size()-r.bytes.size());
}
} // namespace

// Up to four native 1,024-value vectors per physical TsFile value page.
void unpack_alp_hits(std::span<const uint8_t> payload, unsigned mask,
                     std::span<uint32_t> out) {
    if (out.empty() || out.size()>4096 || (mask >> ((out.size()+V-1)/V)))
        throw std::runtime_error("Invalid ALP page or vector mask");
    Reader r{payload};
    const Model model=read_model(r);
    thread_local Workspace work{};
    thread_local std::vector<float> values;
    thread_local Bytes segment;
    for (size_t off=0; mask; off+=V,mask>>=1) {
        if (off>=out.size()) throw std::runtime_error("ALP vector out of range");
        size_t rows=std::min(V,out.size()-off);
        auto vec=take_vector(r,model,rows);
        if (!(mask&1)) continue;
        segment.assign(model.header.begin(),model.header.end());
        segment.insert(segment.end(),vec.begin(),vec.end());
        Reader input{segment};
        values.resize(rows);
        decode_segment(input,values,work);
        if (!input.bytes.empty()) throw std::runtime_error("ALP trailing vector data");
        std::memcpy(out.data()+off,values.data(),rows*4);
    }
}

extern "C" int encode_alp_file(const char* source,const char* target) try {
    if (std::filesystem::exists(target) && std::filesystem::equivalent(source, target))
        throw std::runtime_error("Input and output refer to the same file");
    std::ifstream in(source, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open ALP page source");
    std::ofstream out(target, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open ALP page output");
    auto next=[&] {
        uint32_t n;
        if (!in.read(reinterpret_cast<char*>(&n),4)) throw std::runtime_error("Incomplete source");
        return n;
    };
    std::vector<float> values,check; Bytes encoded; Workspace work{};
    auto pages=next();
    for (uint32_t page=0;page<pages;++page) {
        uint32_t n=next();
        if (!n || n>4096) throw std::runtime_error("Bad page length");
        in.seekg(8*n,std::ios::cur);
        values.resize(n);check.resize(n);
        if (!in.read(reinterpret_cast<char*>(values.data()),4*n)) throw std::runtime_error("Incomplete page");
        encoded.clear();
        encode_segment(values,encoded,work);
        Reader reader{encoded};
        decode_segment(reader,check,work);
        if (!reader.bytes.empty() || std::memcmp(values.data(),check.data(),4*n))
            throw std::runtime_error("ALP bitwise verification failed");
        uint32_t bytes=encoded.size();
        out.write(reinterpret_cast<const char*>(&bytes),4);
        out.write(reinterpret_cast<const char*>(encoded.data()),bytes);
    }
    out.close();
    if (!pages || in.peek()!=std::char_traits<char>::eof() || !out) throw std::runtime_error("Invalid file");
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return -1; }
