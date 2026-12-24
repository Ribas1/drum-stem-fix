#include "Colour.hpp"
#import <Cocoa/Cocoa.h>
#include "TrackCapture.hpp"
#include <atomic>
#include <mutex>
#include <new>
#include <cstring>

@interface SFBundleAnchor : NSObject @end
@implementation SFBundleAnchor @end
namespace {
struct Unit {
    AudioComponentPlugInInterface interface{open, close, lookup, nullptr};
    sf::TrackCapture track;
    sf::Processor dsp;
    HostCallbackInfo host{};
    AURenderCallbackStruct pull{};
    AudioUnitConnection connection{};
    double rate=44100;
    UInt32 maximum=4096;
    bool initialized=false;
    std::atomic<UInt32> bypass{0};
    std::atomic<double> position{-1};
    // Single render reader. Serialize non-render state operations only.
    std::mutex writer;
    sf::Settings slots[3]{};
    std::atomic<int> current{0}, reading{-1};
    std::vector<float> scratch;
    AudioStreamBasicDescription format() const {
        return {rate,kAudioFormatLinearPCM,UInt32(kAudioFormatFlagsNativeFloatPacked) |
                kAudioFormatFlagIsNonInterleaved,4,1,4,2,32,0};
    }
    AudioUnit instance{};
    CFStringRef presetName = CFSTR("Stem Fix");
    ~Unit() {

        CFRelease(presetName);
    }

    struct Listener {
        UInt32 id;
        AudioUnitPropertyListenerProc callback;
        void *context;
    };
    Listener listeners[32]{};

    static OSStatus open(void *self, AudioComponentInstance instance) {
        auto u = static_cast<Unit *>(self);
        u->instance = instance;
        return noErr;
    }
    static OSStatus add(Unit *u, UInt32 id, AudioUnitPropertyListenerProc callback, void *context) {
        if (!callback) return kAudio_ParamError;
        for (auto &entry : u->listeners) {
            if (entry.callback) continue;
            entry = {id, callback, context};
            return noErr;
        }
        return kAudio_MemFullError;
    }
    static OSStatus remove(Unit *u, UInt32 id, AudioUnitPropertyListenerProc callback) {
        for (auto &entry : u->listeners)
            if (entry.id == id && entry.callback == callback) entry = {};
        return noErr;
    }
    static OSStatus removeWithData(Unit *u, UInt32 id, AudioUnitPropertyListenerProc callback, void *context) {
        for (auto &entry : u->listeners)
            if (entry.id == id && entry.callback == callback && entry.context == context) entry = {};
        return noErr;
    }
    void notify(UInt32 id, UInt32 scope) {
        for (auto entry : listeners)
            if (entry.id == id && entry.callback) entry.callback(entry.context, instance, id, scope, 0);
    }
    OSStatus renamePreset(CFStringRef name) {
        if (!name || CFGetTypeID(name) != CFStringGetTypeID()) return kAudioUnitErr_InvalidPropertyValue;
        auto copy = CFStringCreateCopy(nullptr, name);
        if (!copy) return kAudio_MemFullError;
        CFRelease(presetName);
        presetName = copy;
        notify(kAudioUnitProperty_PresentPreset, kAudioUnitScope_Global);
        notify(kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global);
        return noErr;
    }
    static OSStatus close(void *self) { delete static_cast<Unit *>(self); return noErr; }
    static OSStatus initialize(Unit *u) {
        try { u->scratch.resize(2*u->maximum); } catch (...) {return kAudio_MemFullError;}
        u->dsp.reset();u->initialized=true; return noErr;
    }
    static OSStatus uninitialize(Unit *u){u->initialized=false;return noErr;}
    static OSStatus reset(Unit *u,UInt32,UInt32){u->dsp.reset();u->position=-1;return noErr;}
    static OSStatus info(Unit*,UInt32 id,UInt32 scope,UInt32 elem,UInt32 *size,Boolean *writable) {
        if(elem) return kAudioUnitErr_InvalidElement;
        auto prop=[&](UInt32 bytes,bool write=false){
            if(size)*size=bytes;
            if(writable)*writable=write;
            return noErr;
        };
        if(scope==kAudioUnitScope_Input) {
            if(id==kAudioUnitProperty_SetRenderCallback)return prop(sizeof(AURenderCallbackStruct),true);
            if(id==kAudioUnitProperty_MakeConnection)return prop(sizeof(AudioUnitConnection),true);
        }
        if(scope==kAudioUnitScope_Input||scope==kAudioUnitScope_Output) {
            if(id==kAudioUnitProperty_StreamFormat)return prop(sizeof(AudioStreamBasicDescription),true);
            if(id==kAudioUnitProperty_SampleRate)return prop(sizeof(double),true);
            if(id==kAudioUnitProperty_ElementCount)return prop(4);
            if(id==kAudioUnitProperty_ParameterList)return prop(0);
        }
        if(scope!=kAudioUnitScope_Global) return kAudioUnitErr_InvalidScope;
        switch(id) {
            case kAudioUnitProperty_ParameterList:return prop(0);
            case kAudioUnitProperty_SupportedNumChannels:return prop(sizeof(AUChannelInfo));
            case kAudioUnitProperty_MaximumFramesPerSlice:
            case kAudioUnitProperty_BypassEffect:return prop(4,true);
            case kAudioUnitProperty_HostCallbacks:return prop(sizeof(HostCallbackInfo),true);
            case kAudioUnitProperty_PresentPreset:return prop(sizeof(AUPreset),true);
            case kAudioUnitProperty_ClassInfo:return prop(sizeof(CFDictionaryRef),true);
            case kAudioUnitProperty_CocoaUI:return prop(sizeof(AudioUnitCocoaViewInfo));
            case kAudioUnitProperty_Latency:case kAudioUnitProperty_TailTime:
            case sf::positionID:return prop(sizeof(double));
            case sf::commandID:return prop(sizeof(sf::Command),true);
            case sf::progressID:return prop(sizeof(sf::Progress));
            case sf::resultID:return prop(sizeof(sf::Map));
            case sf::settingsID:return prop(sizeof(sf::Settings),true);
            default:return kAudioUnitErr_InvalidProperty;
        }
    }
    static OSStatus get(Unit *u,UInt32 id,UInt32 scope,UInt32 e,void* data,UInt32* size) {
        UInt32 bytes;
        if(auto err=info(u,id,scope,e,&bytes,nullptr))return err;
        if(!size||*size<bytes||(bytes&&!data))return kAudio_ParamError;
        *size=bytes;
        auto put=[&](auto v){std::memcpy(data,&v,sizeof(v));};
        switch(id) {
            case kAudioUnitProperty_SetRenderCallback:put(u->pull);break;
            case kAudioUnitProperty_MakeConnection:put(u->connection);break;
            case kAudioUnitProperty_StreamFormat:put(u->format());break;
            case kAudioUnitProperty_SampleRate:put(u->rate);break;
            case kAudioUnitProperty_ElementCount:put(UInt32(1));break;
            case kAudioUnitProperty_ParameterList:break;
            case kAudioUnitProperty_SupportedNumChannels:put(AUChannelInfo{2,2});break;
            case kAudioUnitProperty_MaximumFramesPerSlice:put(u->maximum);break;
            case kAudioUnitProperty_BypassEffect:put(u->bypass.load());break;
            case kAudioUnitProperty_HostCallbacks:put(u->host);break;
            case kAudioUnitProperty_PresentPreset:CFRetain(u->presetName);put(AUPreset{-1,u->presetName});break;
            case kAudioUnitProperty_CocoaUI:{
                auto view=static_cast<AudioUnitCocoaViewInfo*>(data);
                view->mCocoaAUViewBundleLocation=(__bridge_retained CFURLRef)[NSBundle bundleForClass:SFBundleAnchor.class].bundleURL;
                view->mCocoaAUViewClass[0]=CFSTR("StemFixViewFactory");
                break;
            }
            case kAudioUnitProperty_ClassInfo:{
                std::lock_guard lock(u->writer);
                NSData *payload=[NSData dataWithBytes:&u->slots[u->current] length:sizeof(sf::Settings)];
                NSDictionary *dict=@{@"version":@0,@"type":@(int('aufx')),@"subtype":@(int('StFx')),
                    @"manufacturer":@(int('SeDr')),@"name":(__bridge NSString*)u->presetName,@"sf2":payload};
                put((__bridge_retained CFDictionaryRef)dict); break;
            }
            case sf::settingsID:{
                std::lock_guard lock(u->writer);
                std::memcpy(data,&u->slots[u->current],bytes);break;
            }
            case sf::progressID:put(u->track.progress());break;
            case sf::commandID:put(UInt32(0));break;
            case sf::resultID:{
                sf::Map m;
                auto err=u->track.result(m);
                if(!err)std::memcpy(data,&m,sizeof(m));
                return err;
            }
            case sf::positionID:put(u->position.load());break;
            default:put(0.);
        }
        return noErr;
    }
    OSStatus publish(const void *src) {
        {
            std::lock_guard lock(writer);
            int next=0;
            while(next==current || next==reading) ++next;
            std::memcpy(&slots[next],src,sizeof(sf::Settings));
            if(!slots[next].valid())return kAudioUnitErr_InvalidPropertyValue;
            current=next;
        }
        notify(kAudioUnitProperty_ClassInfo,kAudioUnitScope_Global);
        return noErr;
    }
    static OSStatus set(Unit* u,UInt32 id,UInt32 scope,UInt32 e,const void* data,UInt32 size) {
        UInt32 bytes; Boolean write;
        if(auto err=info(u,id,scope,e,&bytes,&write))return err;
        if(!write)return kAudioUnitErr_PropertyNotWritable;
        if(id==kAudioUnitProperty_HostCallbacks && size<=bytes) {
            u->host={}; if(size&&data)std::memcpy(&u->host,data,size);return noErr;
        }
        if(size!=bytes||!data)return kAudio_ParamError;
        switch(id) {
            case kAudioUnitProperty_SetRenderCallback:
                u->pull=*(const AURenderCallbackStruct*)data; u->connection={};break;
            case kAudioUnitProperty_MakeConnection:
                u->connection=*(const AudioUnitConnection*)data; u->pull={};break;
            case kAudioUnitProperty_StreamFormat:{
                auto f=*(const AudioStreamBasicDescription*)data;
                if(f.mFormatID!=kAudioFormatLinearPCM||f.mChannelsPerFrame!=2||f.mBitsPerChannel!=32||
                   f.mFormatFlags!=u->format().mFormatFlags||f.mFramesPerPacket!=1||f.mBytesPerFrame!=4||
                   f.mBytesPerPacket!=4||!(f.mSampleRate>=8000&&f.mSampleRate<=384000))
                    return kAudioUnitErr_FormatNotSupported;
                u->rate=f.mSampleRate; break;
            }
            case kAudioUnitProperty_SampleRate:{
                double r=*(const double*)data;
                if(!(r>=8000&&r<=384000))return kAudioUnitErr_InvalidPropertyValue;
                u->rate=r;break;
            }
            case kAudioUnitProperty_MaximumFramesPerSlice:{
                auto n=*(const UInt32*)data;
                if(!n||n>1048576)return kAudioUnitErr_InvalidPropertyValue;
                if(u->initialized&&n>u->maximum)return kAudioUnitErr_Initialized;
                u->maximum=n;break;
            }
            case kAudioUnitProperty_BypassEffect:u->bypass=*(const UInt32*)data;break;
            case kAudioUnitProperty_PresentPreset:return u->renamePreset(((const AUPreset*)data)->presetName);
            case kAudioUnitProperty_ClassInfo:{
                auto d=*(const CFDictionaryRef*)data;
                if(!d||CFGetTypeID(d)!=CFDictionaryGetTypeID())return kAudioUnitErr_InvalidPropertyValue;
                auto p=(CFDataRef)CFDictionaryGetValue(d,CFSTR("sf2"));
                bool legacy=!p;
                if(legacy)p=(CFDataRef)CFDictionaryGetValue(d,CFSTR("sf1"));
                CFIndex length=legacy?offsetof(sf::Settings,keep):sizeof(sf::Settings);
                if(!p||CFGetTypeID(p)!=CFDataGetTypeID()||CFDataGetLength(p)!=length)
                    return kAudioUnitErr_InvalidPropertyValue;
                sf::Settings restored{};
                std::memcpy(&restored,CFDataGetBytePtr(p),length);
                auto err=u->publish(&restored);
                if(err)return err;
                auto name=(CFStringRef)CFDictionaryGetValue(d,CFSTR("name"));
                return name?u->renamePreset(name):noErr;
            }
            case sf::commandID:return u->track.command(*(const sf::Command*)data,u->rate);
            case sf::settingsID:return u->publish(data);
            default:return kAudioUnitErr_InvalidProperty;
        }
        u->notify(id,scope);return noErr;
    }
    static OSStatus render(Unit *u,AudioUnitRenderActionFlags* flags,const AudioTimeStamp *ts,
                           UInt32 bus,UInt32 n,AudioBufferList* io) {
        if(!u->initialized)return kAudioUnitErr_Uninitialized;
        if(bus)return kAudioUnitErr_InvalidElement;
        if(n>u->maximum)return kAudioUnitErr_TooManyFramesToProcess;
        if(!ts||!io||io->mNumberBuffers!=2)return kAudio_ParamError;
        for(int ch=0;ch<2;ch++){
            auto& buf=io->mBuffers[ch];
            if(!buf.mData)buf.mData=u->scratch.data()+ch*u->maximum;
            else if(buf.mDataByteSize<n*4)return kAudio_ParamError;
            buf.mDataByteSize=n*4; buf.mNumberChannels=1;
        }
        OSStatus err=kAudioUnitErr_NoConnection;
        if(u->pull.inputProc)err=u->pull.inputProc(u->pull.inputProcRefCon,flags,ts,0,n,io);
        else if(u->connection.sourceAudioUnit)err=AudioUnitRender(u->connection.sourceAudioUnit,
            flags,ts,u->connection.sourceOutputNumber,n,io);
        if(err)return err;
        for(int c=0;c<2;c++)if(!io->mBuffers[c].mData||io->mBuffers[c].mDataByteSize<n*4)return kAudio_ParamError;
        auto h=u->host; double pos=0; Boolean playing=false;
        OSStatus ok=-1;
        if(h.transportStateProc2)ok=h.transportStateProc2(h.hostUserData,&playing,nullptr,nullptr,&pos,nullptr,nullptr,nullptr);
        else if(h.transportStateProc)ok=h.transportStateProc(h.hostUserData,&playing,nullptr,&pos,nullptr,nullptr,nullptr);
        bool valid=!ok && std::isfinite(pos);
        u->position=valid?pos/u->rate:-1;
        if(u->track.feed(valid,playing,pos,u->rate,n,(const float*)io->mBuffers[0].mData,
                         (const float*)io->mBuffers[1].mData)){u->dsp.reset();return noErr;}
        if(!valid||u->bypass){u->dsp.reset();return noErr;}
        int idx=u->current;
        u->reading=idx;
        if(idx==u->current) {
            auto& state=u->slots[idx];
            u->dsp.process(state,u->rate,pos,(float*)io->mBuffers[0].mData,
                           (float*)io->mBuffers[1].mData,n,playing);
        }
        u->reading=-1;
        return noErr;
    }
    static AudioComponentMethod lookup(SInt16 selector) {
        switch (selector) {
            case kAudioUnitAddPropertyListenerSelect: return AudioComponentMethod(add);
            case kAudioUnitRemovePropertyListenerSelect: return AudioComponentMethod(remove);
            case kAudioUnitRemovePropertyListenerWithUserDataSelect: return AudioComponentMethod(removeWithData);
            case kAudioUnitInitializeSelect: return AudioComponentMethod(initialize);
            case kAudioUnitUninitializeSelect: return AudioComponentMethod(uninitialize);
            case kAudioUnitResetSelect: return AudioComponentMethod(reset);
            case kAudioUnitGetPropertyInfoSelect: return AudioComponentMethod(info);
            case kAudioUnitGetPropertySelect: return AudioComponentMethod(get);
            case kAudioUnitSetPropertySelect: return AudioComponentMethod(set);
            case kAudioUnitRenderSelect: return AudioComponentMethod(render);
            default: return nullptr;
        }
    }
};
}

extern "C" AudioComponentPlugInInterface *StemFixFactory(const AudioComponentDescription *) {
    auto unit = new (std::nothrow) Unit;
    return unit ? &unit->interface : nullptr;
}
