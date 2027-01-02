#import <Cocoa/Cocoa.h>
#import <AudioToolbox/AudioToolbox.h>
#include "Prepared.hpp"
#include <cassert>
#include <dlfcn.h>
#include <cstdio>
struct Clock { double pos; const prepared::Frame* data; bool mismatch=false; };
static OSStatus input(void* p, AudioUnitRenderActionFlags*,const AudioTimeStamp*,UInt32,UInt32 n,AudioBufferList* b){
    auto& clock=*static_cast<Clock*>(p);
    for(unsigned i=0;i<n;++i){
        auto f=clock.data[size_t(clock.pos)+i];
        static_cast<float*>(b->mBuffers[0].mData)[i]=f.l+(clock.mismatch && !i?.01f:0.f);
        static_cast<float*>(b->mBuffers[1].mData)[i]=f.r;
    }
    return noErr;
}
static OSStatus timecode(void* p,Boolean* playing,Boolean*,double* pos,Boolean*,double*,double*){
    *playing=true;*pos=static_cast<Clock*>(p)->pos;return noErr;
}
int main(int argc,char** argv){
    assert(argc>=3);
    void* lib=dlopen(argv[1],RTLD_NOW);assert(lib);
    auto factory=(AudioComponentFactoryFunction)dlsym(lib,"SF79Factory");assert(factory);
    AudioComponentDescription desc{'aufx','SfPr','SeDr',0,0};
    auto au=factory(&desc);
    assert(au && !au->Open(au,reinterpret_cast<AudioUnit>(au)));
    auto call=[&](SInt16 op,auto... args){
        auto fn=reinterpret_cast<OSStatus(*)(void*,decltype(args)...)>(au->Lookup(op));
        assert(fn);return fn(au,args...);
    };
    auto set=[&](UInt32 id,const auto& v,UInt32 scope=0){
        assert(!call(kAudioUnitSetPropertySelect,id,scope,UInt32(0),(const void*)&v,UInt32(sizeof v)));
    };
    Clock clock{};
    set(kAudioUnitProperty_SampleRate,48000.,1);
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{input,&clock},1);
    HostCallbackInfo h{};h.hostUserData=&clock;h.transportStateProc=timecode;
    set(kAudioUnitProperty_HostCallbacks,h);
    assert(!call(kAudioUnitInitializeSelect));
    for(int k=2;k<argc;++k)@autoreleasepool {
        NSData* d=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[k]]];
        assert(d && d.length>16000);
        CFDataRef blob=(__bridge CFDataRef)d;
        set(prepared::property,blob);
        clock.data=(const prepared::Frame*)((const char*)d.bytes+16);
        auto frames=d.length/16-1;
        auto test=[&](size_t pos,UInt32 n,bool dry){
            clock.pos=pos;
            struct {UInt32 num;AudioBuffer buffers[2];} b{2,{}};
            AudioUnitRenderActionFlags flags=0;AudioTimeStamp ts{};
            assert(!call(kAudioUnitRenderSelect,&flags,(const AudioTimeStamp*)&ts,UInt32(0),n,(AudioBufferList*)&b));
            for(unsigned i=0;i<n;i++){
                auto f=clock.data[pos+i];
                assert(((float*)b.buffers[0].mData)[i]==(dry?f.l+(clock.mismatch&&!i?.01f:0.f):f.outL));
                assert(((float*)b.buffers[1].mData)[i]==(dry?f.r:f.outR));
            }
        };
        for(size_t p=0;p<frames;p+=511)test(p,UInt32(std::min<size_t>(511,frames-p)),false);
        test(frames/2,123,false);
        clock.mismatch=true;test(frames/2,257,true);clock.mismatch=false;
        set(kAudioUnitProperty_BypassEffect,UInt32(1));test(frames/3,512,true);
        set(kAudioUnitProperty_BypassEffect,UInt32(0));
        printf("Verified %zu frames, seek, mismatch and bypass\n",size_t(frames));
    }
    assert(!call(kAudioUnitUninitializeSelect));assert(!au->Close(au));
}
