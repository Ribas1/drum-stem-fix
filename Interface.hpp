#pragma once
#include "Repair.hpp"
#include <AudioToolbox/AudioToolbox.h>
namespace sf {
constexpr UInt32 settingsID=65001, positionID=65002;
constexpr UInt32 commandID=65003, progressID=65004, resultID=65005;
enum Stage : UInt32 {Idle, Armed, Listening, Complete, Interrupted, NoClock};
enum Command : UInt32 {Arm=1, Finish, Cancel};
struct Progress {Stage stage=Idle; UInt32 milliseconds=0;};
// Keep the 0.2 preset layout. Low two bits encode the audition path.
constexpr int Tone=4,Width=8,Tail=16,Kick=32,Snare=64,Options=124;
struct Settings {
    Map map{};
    float amount=.7f;
    int mode=0; // 0 dry, 1 repaired, 2 matched dry, 3 matched repair
    std::array<uint8_t,maxSections> keep{};
    void reference(int i){map.select(i,keep.data());}
    void toggle(int i){
        if(i<0||i>=map.count)return;
        keep[i]^=1;
        reference(map.ref);
    }
    bool valid() const {
        for(int i=0;i<maxSections;i++)
            if(keep[i]&&(keep[i]!=1||i>=map.count||map.gain[i]!=0))return false;
        return (map.count==0 ? map.ref==0 : map.valid()) && amount>=0 && amount<=1 && mode>=0 && mode<=127;
    }
    double factor(double t) const {
        if(!map.count || !(mode&3) || !(t>=0 && t<map.seconds)) return 1;
        if((mode&3)==2) return pow(10.,-amount*std::max(0.f,map.match)/20.);
        return map.factor(t,amount,(mode&3)==3);
    }
};
}
