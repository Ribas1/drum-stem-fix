#pragma once
#include <atomic>
#include <mutex>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
namespace prepared {
constexpr uint32_t property = 65079;
struct Frame { float l,r,outL,outR; };
static_assert(sizeof(Frame)==16);
class Player {
    std::mutex writer;
    std::vector<Frame> clips[3];
    std::atomic<int> current{0},reading{-1};
public:
    // Called off the audio thread. Publish only validated, immutable data.
    bool load(const void* ptr,size_t bytes) {
        if(!ptr || bytes<32 || bytes>16+48000ull*600*16 || bytes%16 ||
           std::memcmp(ptr,"STEM79LE",8)) return false;
        uint32_t meta[2];
        std::memcpy(meta,static_cast<const char*>(ptr)+8,8);
        if(meta[0]!=48000 || meta[1]!=bytes/16-1) return false;
        std::lock_guard lock(writer);
        std::vector<Frame> data;
        try {data.resize(meta[1]);} catch(...) {return false;}
        std::memcpy(data.data(),static_cast<const char*>(ptr)+16,bytes-16);
        for(auto f:data)
            if(!(std::abs(f.l)<=1 && std::abs(f.r)<=1 &&
                 std::abs(f.outL)<1 && std::abs(f.outR)<1))return false;
        int idx=0;
        while(idx==current || idx==reading)++idx;
        clips[idx].swap(data);
        current=idx;
        return true;
    }
    bool play(double pos,double rate,float* l,float* r,size_t count) noexcept {
        if(rate!=48000 || !l || !r || !(pos>=0 && pos<=28800000) ||
           std::floor(pos)!=pos || !count)return false;
        int idx=current;
        reading=idx;
        bool matched=false;
        if(idx==current){
            const auto& data=clips[idx];
            const size_t start=size_t(pos);
            if(start<data.size() && count<=data.size()-start){
                const auto* f=data.data()+start;
                matched=true;
                for(size_t i=0;i<count;++i)
                    if(!(std::abs(l[i]-f[i].l)<=1e-6f && std::abs(r[i]-f[i].r)<=1e-6f)){
                        matched=false; break;
                    }
                if(matched)for(size_t i=0;i<count;++i){l[i]=f[i].outL;r[i]=f[i].outR;}
            }
        }
        reading=-1;
        return matched;
    }
};
}
