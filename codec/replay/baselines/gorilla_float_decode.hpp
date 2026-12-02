#pragma once
struct GorillaBits {
    const uint8_t* base; size_t bytes; unsigned bit=0;
    uint32_t take(unsigned n) {
        require(n>0 && n<=32 && bit+n<=8*bytes,"Truncated Gorilla bits");
        uint64_t word;
        std::memcpy(&word,base+bit/8,8);  // private scratch has eight guard bytes
        word=__builtin_bswap64(word)<<(bit%8);
        bit+=n; return uint32_t(word>>(64-n));
    }
};
static void gorilla(const uint8_t* p,size_t bytes,int start,int width, float* dst) {
    GorillaBits bits{p,bytes};
    uint32_t prev=bits.take(32);
    unsigned n=32,trail=0;
    for(int i=0;i<start+width;i++) {
        if(i && bits.take(1)){
            if(bits.take(1)){
                unsigned lead=bits.take(5);
                n=bits.take(5)+1;
                require(n+lead<=32,"Invalid Gorilla field");
                trail=32-lead-n;
            }
            prev^=bits.take(n)<<trail;
        }
        if(i>=start) std::memcpy(dst+i-start,&prev,4);
    }
}
