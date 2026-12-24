#include <chrono>
#include "TrackCapture.hpp"
#include "AudioFile.hpp"
#include <cassert>
#include <dlfcn.h>
#include <cstdio>

struct Clock { double position; bool playing=true; };
struct Drums {
    int rate,frame=0;
    float sample(int i) const {
        double t=(i%(rate/2))/double(rate);
        return .45*sin((i%rate<rate/2?65:190)*t*6.283185307)*exp(-t*24)*(i<8*rate?1:pow(10.,-.1));
    }
};
OSStatus pull(void* ctx,AudioUnitRenderActionFlags*,const AudioTimeStamp*,UInt32,UInt32 n,AudioBufferList* b){
    if(ctx){
        auto& drums=*(Drums*)ctx;
        for(unsigned i=0;i<n;i++){
            float v=drums.sample(drums.frame++);
            ((float*)b->mBuffers[0].mData)[i]=v;
            ((float*)b->mBuffers[1].mData)[i]=v*.8f;
        }
        return 0;
    }
    for(int c=0;c<2;c++) std::fill_n((float*)b->mBuffers[c].mData,n,c?-.25f:.5f);
    return 0;
}
OSStatus clockProc(void *ptr,Boolean *play,Boolean*,double* pos,Boolean*,double*,double*){
    *play=((Clock*)ptr)->playing; *pos=((Clock*)ptr)->position;return 0;
}
void exercise(AudioComponentFactoryFunction factory,AudioComponentDescription d,double rate,UInt32 n) {
    auto u=factory(&d);
    assert(u && !u->Open(u,reinterpret_cast<AudioUnit>(u)));
    auto call=[&](SInt16 op, auto... args){
        auto fn=reinterpret_cast<OSStatus(*)(void*,decltype(args)...)>(u->Lookup(op));
        assert(fn);
        return fn(u,args...);
    };
    auto set=[&](UInt32 id,const auto& v,UInt32 scope=0){
        assert(!call(kAudioUnitSetPropertySelect,id,scope,UInt32(0),(const void*)&v,UInt32(sizeof v)));
    };
    auto get=[&](UInt32 id,auto& v){
        UInt32 bytes=sizeof v;
        assert(!call(kAudioUnitGetPropertySelect,id,UInt32(0),UInt32(0),(void*)&v,&bytes));
    };
    AudioUnitCocoaViewInfo view{};
    get(kAudioUnitProperty_CocoaUI,view);
    NSString *bundleURL=[(__bridge NSURL*)view.mCocoaAUViewBundleLocation path];
    assert([bundleURL.lastPathComponent isEqualToString:@"StemFix.component"]);
    assert(NSClassFromString((__bridge NSString*)view.mCocoaAUViewClass[0]));
    CFRelease(view.mCocoaAUViewBundleLocation);
    CFRelease(view.mCocoaAUViewClass[0]);
    set(kAudioUnitProperty_SampleRate,rate,1);
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{pull,nullptr},1);
    Clock host{12*rate};auto& position=host.position;
    HostCallbackInfo h{};
    h.hostUserData=&host; h.transportStateProc=clockProc;
    set(kAudioUnitProperty_HostCallbacks,h);
    assert(!call(kAudioUnitInitializeSelect));
    sf::Settings st{};
    st.map.count=2;st.map.seconds=16;st.map.gain[1]=-2;st.mode=1;st.amount=1;
    auto render=[&](float g,Drums* drums=nullptr){
        AudioTimeStamp ts{};ts.mFlags=kAudioTimeStampSampleTimeValid;ts.mSampleTime=position;
        struct {UInt32 num;AudioBuffer buffers[2];} b{2,{}};
        AudioUnitRenderActionFlags flags=0;
        assert(!call(kAudioUnitRenderSelect,&flags,(const AudioTimeStamp*)&ts,UInt32(0),n,(AudioBufferList*)&b));
        for(int c=0;c<2;c++)for(unsigned i=0;i<n;i++)
            assert(fabs(((float*)b.buffers[c].mData)[i]-(drums?drums->sample(drums->frame-int(n)+i)*(c?.8f:1.f):(c?-.25f:.5f)*g))<.00001);
    };
    render(1); set(sf::settingsID,st);render(pow(10.,-.1));
    st.map.offset=12;set(sf::settingsID,st);render(1);
    st.map.offset=0;st.amount=0;set(sf::settingsID,st);render(1);
    st.amount=1;st.map.match=1.5;st.mode=2;set(sf::settingsID,st);render(pow(10.,-1.5/20));
    st.mode=3;set(sf::settingsID,st);render(pow(10.,-.1));
    st.mode=1;set(sf::settingsID,st);
    CFDictionaryRef saved{};
    get(kAudioUnitProperty_ClassInfo,saved);
    set(sf::settingsID,sf::Settings{});render(1);
    set(kAudioUnitProperty_ClassInfo,saved);CFRelease(saved);render(pow(10.,-.1));
    struct Legacy {sf::Map map;float amount;int mode;};
    static_assert(sizeof(Legacy)==offsetof(sf::Settings,keep));
    Legacy old{st.map,st.amount,st.mode};
    NSData *payload=[NSData dataWithBytes:&old length:sizeof(old)];
    NSDictionary *legacy=@{@"sf1":payload};
    set(kAudioUnitProperty_ClassInfo,(__bridge CFDictionaryRef)legacy);
    sf::Settings recalled;get(sf::settingsID,recalled);
    assert(recalled.map.gain[1]==-2&&!recalled.keep[1]);
    render(pow(10.,-.1));
    set(kAudioUnitProperty_BypassEffect,UInt32(1));render(1);
    set(kAudioUnitProperty_BypassEffect,UInt32(0));position=0;render(1);
    position=12*rate;set(kAudioUnitProperty_HostCallbacks,HostCallbackInfo{});render(1);
    auto progress=[&](){ sf::Progress p;get(sf::progressID,p);return p; };
    set(sf::commandID,sf::Arm);render(1);assert(progress().stage==sf::NoClock);
    set(kAudioUnitProperty_HostCallbacks,h);
    set(sf::commandID,sf::Arm);render(1);position-=n;render(1);
    assert(progress().stage==sf::Interrupted);
    set(sf::commandID,sf::Arm);render(1);set(sf::commandID,sf::Cancel);
    assert(progress().stage==sf::Idle);
    position=3.25*rate;host.playing=false;
    set(sf::commandID,sf::Arm);render(1);assert(progress().stage==sf::Armed);
    Drums drums{int(rate)};
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{pull,&drums},1);
    host.playing=true;
    UInt32 block=n;
    while(drums.frame<16*rate){
        n=std::min(block,UInt32(16*rate-drums.frame));
        render(1,&drums);position+=n;
    }
    n=block;
    assert(progress().stage==sf::Listening && progress().milliseconds==16000);
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{pull,nullptr},1);
    if(block==128)set(sf::commandID,sf::Finish);
    else {host.playing=false;render(1);}
    assert(progress().stage==sf::Complete);
    get(sf::resultID,st.map);
    assert(st.map.offset==3.25 && st.map.count==2 && st.map.seconds==16);
    st.map.select(0);
    assert(std::abs(st.map.gain[1]-2)<.01);
    set(sf::settingsID,st);host.playing=true;
    position=15.25*rate;render(pow(10.,st.map.gain[1]/20.));
    st.toggle(1);assert(st.keep[1]&&!st.map.gain[1]);
    set(sf::settingsID,st);render(1);
    get(kAudioUnitProperty_ClassInfo,saved);
    set(sf::settingsID,sf::Settings{});
    set(kAudioUnitProperty_ClassInfo,saved);CFRelease(saved);
    get(sf::settingsID,recalled);assert(recalled.keep[1]);render(1);
    recalled.toggle(1);assert(recalled.map.gain[1]>1.99);
    position=20*rate;render(1);
    assert(!call(kAudioUnitUninitializeSelect));assert(!u->Close(u));
    printf("PASS track capture, replay, render, state, bypass, seek, missing clock %.0f/%u\n",rate,n);
}
struct Source {
    float *left,*right;
    static OSStatus read(void* ctx,AudioUnitRenderActionFlags*,const AudioTimeStamp*,UInt32,UInt32 n,AudioBufferList* b){
        auto& self=*(Source*)ctx;
        std::copy_n(self.left,n,(float*)b->mBuffers[0].mData);
        std::copy_n(self.right,n,(float*)b->mBuffers[1].mData);
        return noErr;
    }
};
void compareRender(AudioComponentFactoryFunction factory,AudioComponentDescription d,NSURL* src,NSURL* dest,sf::Job& job,int trial){
    auto u=factory(&d);assert(u&&!u->Open(u,reinterpret_cast<AudioUnit>(u)));
    auto call=[&](SInt16 op, auto... args){
        auto fn=reinterpret_cast<OSStatus(*)(void*,decltype(args)...)>(u->Lookup(op));
        assert(fn&&!fn(u,args...));
    };
    auto set=[&](UInt32 id,const auto& v,UInt32 scope=0){
        call(kAudioUnitSetPropertySelect,id,scope,UInt32(0),(const void*)&v,UInt32(sizeof v));
    };
    Clock host{0};Source source{};
    HostCallbackInfo h{};h.hostUserData=&host;h.transportStateProc=clockProc;
    set(kAudioUnitProperty_SampleRate,job.rate,1);
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{Source::read,&source},1);
    set(kAudioUnitProperty_HostCallbacks,h);
    auto s=job.result;s.mode|=1;
    s.map.offset=(trial%2?-1.:1.)*((trial%601)*.125+.008);
    set(sf::settingsID,s);
    CFDictionaryRef saved{};
    UInt32 bytes=sizeof(saved);
    call(kAudioUnitGetPropertySelect,UInt32(kAudioUnitProperty_ClassInfo),UInt32(0),UInt32(0),(void*)&saved,&bytes);
    set(sf::settingsID,sf::Settings{});
    set(kAudioUnitProperty_ClassInfo,saved);CFRelease(saved);
    sf::Settings restored;
    bytes=sizeof(restored);
    call(kAudioUnitGetPropertySelect,sf::settingsID,UInt32(0),UInt32(0),(void*)&restored,&bytes);
    assert(restored.keep==s.keep&&restored.mode==s.mode&&restored.amount==s.amount&&restored.map.ref==s.map.ref&&restored.map.offset==s.map.offset);
    call(kAudioUnitInitializeSelect);
    auto input=[[AVAudioFile alloc] initForReading:src error:nullptr];
    auto output=[[AVAudioFile alloc] initForReading:dest error:nullptr];
    auto a=[[AVAudioPCMBuffer alloc] initWithPCMFormat:input.processingFormat frameCapacity:1024];
    auto b=[[AVAudioPCMBuffer alloc] initWithPCMFormat:output.processingFormat frameCapacity:1024];
    unsigned seed=trial+1;
    double peak=0,error=0;
    for(int64_t i=0;i<job.length;i+=a.frameLength)@autoreleasepool{
        seed=1664525u*seed+1013904223u;
        UInt32 n=std::min<int64_t>(1+seed%1024,job.length-i);
        assert([input readIntoBuffer:a frameCount:n error:nullptr]&&a.frameLength==n);
        assert([output readIntoBuffer:b frameCount:n error:nullptr]&&b.frameLength==n);
        source={a.floatChannelData[0],a.floatChannelData[input.processingFormat.channelCount-1]};
        host.position=i+job.rate*s.map.offset;
        AudioTimeStamp ts{};ts.mFlags=kAudioTimeStampSampleTimeValid;ts.mSampleTime=host.position;
        struct {UInt32 num;AudioBuffer buffers[2];} buf{2,{}};
        AudioUnitRenderActionFlags flags=0;
        call(kAudioUnitRenderSelect,&flags,(const AudioTimeStamp*)&ts,UInt32(0),n,(AudioBufferList*)&buf);
        for(UInt32 c=0;c<output.processingFormat.channelCount;c++)for(unsigned j=0;j<n;j++){
            double x=((float*)buf.buffers[c].mData)[j];
            assert(std::isfinite(x));
            double dry=a.floatChannelData[c][j];
            if(!s.amount||s.keep[int((i+j)/job.rate)/sf::span])assert(x==dry);
            assert(std::abs(x)<=std::max(.89126,std::abs(dry))+.00001);
            peak=std::max(peak,std::abs(x));
            error=std::max(error,std::abs(x-b.floatChannelData[c][j]));
        }
    }
    printf("AU peak %.3f dBFS, maximum export error %.9f\n",sf::db(peak*peak),error);
    assert(error<.00001);
    call(kAudioUnitUninitializeSelect);assert(!u->Close(u));
}
// Feed a compiled stereo effect at wall-clock speed without opening a device.
// Callback durations include source copying and exclude checks and pacing.
static int stress(AudioComponentFactoryFunction factory,AudioComponentDescription d,NSURL* url,int seconds){
    using Timer=std::chrono::steady_clock;
    sf::Job job;
    if(seconds<=0||!job.process(url)||job.length>job.rate*600)return 2;
    auto input=[[AVAudioFile alloc] initForReading:url error:nullptr];
    auto audio=[[AVAudioPCMBuffer alloc] initWithPCMFormat:input.processingFormat frameCapacity:job.length];
    if(![input readIntoBuffer:audio error:nullptr]||audio.frameLength!=job.length)return 2;
    auto u=factory(&d);assert(u&&!u->Open(u,reinterpret_cast<AudioUnit>(u)));
    auto call=[&](SInt16 op, auto... args){
        auto fn=reinterpret_cast<OSStatus(*)(void*,decltype(args)...)>(u->Lookup(op));
        assert(fn&&!fn(u,args...));
    };
    auto set=[&](UInt32 id,const auto& v,UInt32 scope=0){
        call(kAudioUnitSetPropertySelect,id,scope,UInt32(0),(const void*)&v,UInt32(sizeof v));
    };
    Clock host{0};Source source{};
    HostCallbackInfo h{};h.hostUserData=&host;h.transportStateProc=clockProc;
    set(kAudioUnitProperty_SampleRate,job.rate,1);
    set(kAudioUnitProperty_SetRenderCallback,AURenderCallbackStruct{Source::read,&source},1);
    set(kAudioUnitProperty_HostCallbacks,h);
    call(kAudioUnitInitializeSelect);
    int64_t cursor=0,total=0;
    int pass=0,updates=0,blocks=0,over=0;
    double longest=0,peak=0;
    UInt32 bypass=0;
    auto start=Timer::now(),deadline=start;
    auto report=[&](const char* tag){
        printf("%s audio_s=%.2f loops=%d blocks=%d updates=%d over_budget=%d max_us=%.1f peak_db=%.2f\n",
            tag,total/job.rate,pass,blocks,updates,over,longest,sf::db(peak*peak));
        fflush(stdout);
    };
    while(Timer::now()-start<std::chrono::seconds(seconds)){
        UInt32 block=std::array<UInt32,4>{512,128,1024,256}[pass%4];
        UInt32 n=std::min<int64_t>(block,job.length-cursor);
        if(!cursor||total>=int64_t(updates)*job.rate*2){
            auto& s=job.result;
            s.mode=(updates%5?1:0)|(updates%32)*4;
            s.amount=(updates%11)/10.f;
            bypass=updates%13==0;
            set(kAudioUnitProperty_BypassEffect,bypass);set(sf::settingsID,s);
            updates++;
        }
        source={audio.floatChannelData[0]+cursor,audio.floatChannelData[input.processingFormat.channelCount-1]+cursor};
        host.position=cursor;
        AudioTimeStamp ts{};ts.mFlags=kAudioTimeStampSampleTimeValid;ts.mSampleTime=cursor;
        struct {UInt32 num;AudioBuffer buffers[2];} buf{2,{}};
        AudioUnitRenderActionFlags flags=0;
        auto tick=Timer::now();
        call(kAudioUnitRenderSelect,&flags,(const AudioTimeStamp*)&ts,UInt32(0),n,(AudioBufferList*)&buf);
        double us=std::chrono::duration<double,std::micro>(Timer::now()-tick).count();
        longest=std::max(longest,us);over+=us>1e6*n/job.rate;
        for(int c=0;c<2;c++)for(unsigned j=0;j<n;j++){
            float x=((float*)buf.buffers[c].mData)[j];
            assert(std::isfinite(x));
            if(bypass)assert(x==(c?source.right:source.left)[j]);
            peak=std::max(peak,std::abs(double(x)));
        }
        blocks++;cursor+=n;total+=n;
        if(cursor==job.length){cursor=0;pass++;report("LOOP");}
        if(blocks%10000==0)report("CHECK");
        deadline+=std::chrono::duration_cast<Timer::duration>(std::chrono::duration<double>(n/job.rate));
        if(Timer::now()-deadline>std::chrono::seconds(1))deadline=Timer::now();
        std::this_thread::sleep_until(deadline);
    }
    call(kAudioUnitUninitializeSelect);assert(!u->Close(u));
    report("DONE");return 0;
}
int main(int argc,char** argv) { @autoreleasepool {
    AudioComponentDescription d{'aufx','StFx','SeDr',kAudioComponentFlag_SandboxSafe,0};
    assert(argc>1);
    void *bundle=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!bundle){puts(dlerror());return 1;}
    auto factory=(AudioComponentFactoryFunction)dlsym(bundle,"StemFixFactory");
    assert(factory);
    if(argc==5&&!strcmp(argv[2],"--stress"))
        return stress(factory,d,[NSURL fileURLWithPath:@(argv[3])],atoi(argv[4]));

    for(double rate:{44100,48000}) for(int n:{64,128,512}) exercise(factory,d,rate,n);
    if(argc==4) {
        NSURL *src=[NSURL fileURLWithPath:@(argv[2])], *dest=[NSURL fileURLWithPath:@(argv[3])];
        assert(![NSFileManager.defaultManager fileExistsAtPath:dest.path]);
        sf::Job job;
        assert(job.process(src));
        auto &m=job.result.map;
        sf::TrackCapture track;
        assert(!track.command(sf::Arm,job.rate));
        AVAudioFile *input=[[AVAudioFile alloc] initForReading:src error:nullptr];
        auto buf=[[AVAudioPCMBuffer alloc] initWithPCMFormat:input.processingFormat frameCapacity:512];
        for(int64_t i=0;i<job.length;i+=buf.frameLength){
            assert([input readIntoBuffer:buf error:nullptr] && buf.frameLength);
            assert(track.feed(true,true,i+job.rate,job.rate,buf.frameLength,
                buf.floatChannelData[0],buf.floatChannelData[input.processingFormat.channelCount-1]));
        }
        assert(!track.command(sf::Finish,job.rate));
        sf::Map live;
        assert(!track.result(live) && live.offset==1 && live.seconds==m.seconds);
        assert(live.count==m.count && live.ref==m.ref);
        for(int i=0;i<m.count;i++)assert(live.gain[i]==m.gain[i]);
        puts("PASS streaming and file repair agree");
        printf("reference %d seconds, %d sections\n",m.ref*8,m.count);
        for(int i=0;i<m.count;i++) {
            auto d=sf::compare(m.stats[i],m.stats[m.ref]);
            printf("%d gain %.2f drift %.2f %s%s%s%s\n",i*8,m.gain[i],d.drift,
                d.width?"width ":"",d.snare?"snare ":"",d.kick?"kick ":"",d.decay?"tail":"");
        }
        int trial=getenv("SF_TRIAL")?std::max(0,atoi(getenv("SF_TRIAL"))):0;
        job.result.mode=trial%32==0?sf::Options:(trial%32-1)*4;
        if(trial){
            job.result.amount=float(trial%11)/10;
            if(trial%3){
                int ref=trial%m.count;
                for(int j=0;j<m.count;j++){
                    int i=(ref+j)%m.count;
                    if(m.stats[i].usable()){m.select(i);break;}
                }
            }
        }
        if(trial%2)for(int i=1;i<m.count;i+=4)job.result.toggle(i);
        int moves[6]{};
        for(int i=0;i<m.count;i++){
            auto p=sf::plan(job.result,i);
            moves[0]+=m.gain[i]!=0;moves[1]+=p.kick!=0;moves[2]+=p.snare!=0;
            moves[3]+=p.tail!=0;moves[4]+=(p.box!=0||p.crack!=0);moves[5]+=p.side!=0;
        }
        printf("Level %d kick %d snare %d tail %d tone %d width %d\n",moves[0],moves[1],moves[2],moves[3],moves[4],moves[5]);
        assert(job.process(src,dest));
        compareRender(factory,d,src,dest,job,trial);
        sf::Job check;assert(check.process(dest));
        assert(job.length==check.length && job.rate==check.rate);
        if(trial%2){
            assert(job.process(src));
            for(auto flag:job.result.keep)assert(!flag);
        }
        sf::Job stop;stop.cancel=true;assert(!stop.process(src));
        puts("PASS file round trip and cancellation");
    }
}}
