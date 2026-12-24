#import <Cocoa/Cocoa.h>
#include "Interface.hpp"
#include <cassert>
#include <cstring>

// Isolated AppKit view. No application, window, registrar or user project.
struct Host {
    sf::Settings config{};
    sf::Progress progress{};
    sf::Map result{};
};
static OSStatus fakeGet(AudioUnit u,UInt32 id,UInt32,UInt32,void *out,UInt32 *size){
    auto& h=*reinterpret_cast<Host*>(u);
    auto send=[&](const auto& value){
        assert(*size==sizeof(value));std::memcpy(out,&value,*size);return noErr;
    };
    if(id==sf::settingsID)return send(h.config);
    if(id==sf::progressID)return send(h.progress);
    if(id==sf::resultID){
        assert(h.progress.stage==sf::Complete);h.progress={};return send(h.result);
    }
    return kAudioUnitErr_InvalidProperty;
}
static OSStatus fakeSet(AudioUnit u,UInt32 id,UInt32,UInt32,const void *in,UInt32 size){
    auto& h=*reinterpret_cast<Host*>(u);
    if(id==sf::settingsID){
        assert(size==sizeof(h.config));std::memcpy(&h.config,in,size);
        assert(h.config.valid());return noErr;
    }
    if(id==sf::commandID){
        auto cmd=*static_cast<const sf::Command*>(in);
        h.progress.stage=cmd==sf::Arm?sf::Armed:cmd==sf::Finish?sf::Complete:sf::Idle;
        return noErr;
    }
    return kAudioUnitErr_InvalidProperty;
}
#define AudioUnitGetProperty fakeGet
#define AudioUnitSetProperty fakeSet
#import "Editor.mm"
#undef AudioUnitGetProperty
#undef AudioUnitSetProperty

static NSButton* button(SFPane* pane,NSString* title){
    for(NSView* v in pane.subviews)if([v isKindOfClass:NSButton.class]&&
        [((NSButton*)v).title isEqual:title])return (NSButton*)v;
    return nil;
}
static void checkBounds(SFPane* pane){
    for(NSView* a in pane.subviews){
        assert(NSContainsRect(pane.bounds,a.frame));
        for(NSView* b in pane.subviews)if(a!=b)assert(!NSIntersectsRect(a.frame,b.frame));
    }
}
int main(){@autoreleasepool{
    SFPane *standalone=[[SFPane alloc] initWithUnit:nullptr];
    checkBounds(standalone);
    assert(button(standalone,@"Open stem…").enabled&&!button(standalone,@"Analyse track"));
    Host h;
    auto unit=reinterpret_cast<AudioUnit>(&h);
    SFPane *pane=[[SFPane alloc] initWithUnit:unit];
    checkBounds(pane);
    auto arm=button(pane,@"Analyse track"),cancel=button(pane,@"Cancel");
    assert(arm.enabled&&!button(pane,@"Open stem…")&&!cancel.enabled);
    [pane trackAction:arm];assert(!arm.enabled&&cancel.enabled);
    [pane trackAction:cancel];assert(arm.enabled&&!cancel.enabled);
    h.result.count=3;h.result.seconds=24;h.result.offset=1;
    for(int i=0;i<3;i++){
        auto& z=h.result.stats[i];
        z.kick=-20+i;z.snare=-22+i;z.rms=-25;z.peak=.5;z.kicks=z.snares=6;
    }
    h.result.stats[1].snare=-21.8;
    h.result.stats[1].kick=-18.4;
    h.result.select(0);
    assert([notes(h.result,1) containsString:@"Protect snare"]);
    h.result.stats[1].snare=-21;h.result.stats[1].kick=-19;
    h.result.select(0);
    [pane trackAction:arm];h.progress.stage=sf::Listening;[pane pollTrack];
    assert([arm.title isEqual:@"Finish"]);[pane trackAction:arm];
    assert(h.config.map.count==3&&h.config.mode==0);
    for(NSString* name in @[@"Tail",@"Tone",@"Width",@"Kick",@"Snare"]){
        NSButton* option=button(pane,name);assert(option.enabled);
        option.state=NSControlStateValueOn;[pane change:option];
    }
    assert(h.config.mode==sf::Options);
    [pane setValue:@1 forKey:@"selected"];[pane updateControls];
    assert(button(pane,@"Keep original").enabled);
    [pane protect:nil];assert(h.config.keep[1]&&!h.config.map.gain[1]);
    [pane undo:nil];assert(!h.config.keep[1]&&h.config.map.gain[1]==-1);
    [pane protect:nil];
    [pane setValue:@2 forKey:@"selected"];[pane reference:nil];
    assert(h.config.keep[1]&&h.config.map.ref==2);
    pane=[[SFPane alloc] initWithUnit:unit];
    assert(button(pane,@"Snare").state==NSControlStateValueOn);
    [pane trackAction:button(pane,@"Analyse track")];
    h.progress.stage=sf::Interrupted;[pane pollTrack];
    assert(h.config.keep[1]&&h.config.map.ref==2);
    h.progress.stage=sf::Complete;[pane pollTrack];
    assert(!h.config.keep[1]&&h.config.map.ref==0&&h.config.mode==sf::Options);
    puts("PASS editor bounds, host capture, options, protection, undo, rescan");
}}
