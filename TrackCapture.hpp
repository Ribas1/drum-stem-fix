#pragma once
#include "Interface.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>

namespace sf {
// The audio callback is the sole writer of the scan while armed. Control
// operations wait only for an in-flight buffer, never the other way round.
class TrackCapture {
    std::mutex control;
    std::atomic_flag busy=ATOMIC_FLAG_INIT;
    std::atomic<Stage> stage{Idle};
    std::atomic<UInt32> milliseconds{0};
    std::unique_ptr<Scan> scan;
    int64_t frames=0;
    double origin=0;
    struct Release {
        std::atomic_flag &flag;
        ~Release(){flag.clear();}
    };
    void take() {while(busy.test_and_set()) std::this_thread::yield();}
public:
    Progress progress() const {return {stage.load(),milliseconds.load()};}
    OSStatus command(Command c,double rate) {
        std::lock_guard lock(control);
        if(c==Arm) {
            if(!(rate>=16000 && rate<=192000) || rate!=int(rate) || int(rate)%100)
                return kAudioUnitErr_FormatNotSupported;
            if(stage==Armed||stage==Listening)return kAudioUnitErr_CannotDoInCurrentContext;
            try {
                auto fresh=std::make_unique<Scan>(int(rate));
                // Preallocate the entire 30-minute summary off the render thread.
                fresh->frames.resize(maxSections*span*100);
                fresh->frames.clear();
                take();
                Release release{busy};
                scan.swap(fresh);frames=0;milliseconds=0;stage=Armed;
            } catch(...) {return kAudio_MemFullError;}
            return noErr;
        }
        take();
        Release release{busy};
        if(c==Cancel){stage=Idle;scan.reset();milliseconds=0;return noErr;}
        if(c==Finish && (stage==Listening||stage==Complete)){stage=Complete;return noErr;}
        return kAudioUnitErr_InvalidPropertyValue;
    }
    OSStatus result(Map& map) {
        std::lock_guard lock(control);
        if(stage!=Complete) return kAudioUnitErr_CannotDoInCurrentContext;
        take();
        Release release{busy};
        stage=Idle;
        auto done=std::move(scan);
        try {
            done->flush();
            map=build(*done,frames);
            map.offset=origin/done->rate;
            if(!map.valid())return kAudioUnitErr_InvalidPropertyValue;
        }catch(...){return kAudioUnitErr_InvalidPropertyValue;}
        return noErr;
    }
    // Return true to keep the analysed signal dry. No file IO, allocation,
    // map construction, or blocking on the audio thread.
    bool feed(bool clock,bool playing,double pos,double rate,UInt32 n,
              const float* l,const float* r) noexcept {
        auto s=stage.load();
        if(s!=Armed && s!=Listening)return false;
        if(busy.test_and_set())return true;
        Release release{busy};
        s=stage.load();
        if(s!=Armed && s!=Listening)return false;
        if(!clock || !std::isfinite(pos)){stage=NoClock;return true;}
        if(!playing){if(s==Listening)stage=Complete;return true;}
        if(!n)return true;
        if(s==Armed)origin=pos;
        if(rate!=scan->rate || std::abs(pos-(origin+frames))>2) {
            stage=Interrupted;return true;
        }
        auto remaining=int64_t(maxSections)*span*scan->rate-frames;
        auto count=std::min<int64_t>(remaining,n);
        for(int64_t i=0;i<count;i++){
            if(!std::isfinite(l[i])||!std::isfinite(r[i])){stage=Interrupted;return true;}
            scan->add(l[i],r[i]);
        }
        frames+=count;
        milliseconds=UInt32(frames*1000/scan->rate);
        stage=count==remaining?Complete:Listening;
        return true;
    }
};
}
