#pragma once
#include "Interface.hpp"

namespace sf {
// Signed changes in dB. Use only a persistent shift relative to a populated
// reference. One anomalous fill is insufficient to enable an EQ move.
struct Move {
    double box=0, crack=0, side=0, tail=0, kick=0, snare=0;
};
inline Move plan(const Settings& s,int i) {
    auto& m=s.map;
    if(i<0||i>=m.count||i==m.ref||s.keep[i]||!(s.mode&Options))return {};
    auto& z=m.stats[i];auto& r=m.stats[m.ref];
    if(!r.usable()||!z.usable()||z.rms<-60||r.rms<-60||z.correlation<0||r.correlation<0)return {};
    auto persistent=[&](double Section::*field,double threshold,double limit) {
        double base=r.*field, delta=z.*field-base;
        if(std::abs(delta)<threshold||base<-45||z.*field<-45)return 0.;
        for(int j:{i-1,i+1})if(j>=0&&j<m.count&&m.stats[j].usable()){
            auto& other=m.stats[j];
            double d=other.*field-base;
            if(other.*field>=-45 && other.rms>=-60 && other.correlation>=0 &&
               d*delta>0 && std::abs(d)>=threshold*.75)
                return std::clamp(-delta*.5,-limit,limit);
        }
        return 0.;
    };
    Move a;
    if(s.mode&Tone){
        a.box=persistent(&Section::box,3.,1.5);
        a.crack=persistent(&Section::crack,2.,1.5);
    }
    if((s.mode&Width)&&z.width>-32&&r.width>-32&&z.width<-4&&r.width<-4)
        a.side=persistent(&Section::width,3.,2.);
    if((s.mode&Tail)&&z.tails>=4&&r.tails>=4&&z.tail>r.tail+4) {
        for(int j:{i-1,i+1})if(j>=0&&j<m.count&&m.stats[j].tails>=4&&
                m.stats[j].tail>r.tail+3&&m.stats[j].usable())
            a.tail=std::max(-3.,(r.tail-z.tail)*.4);
    }
    // Only address residual imbalance. Whole-stem correction takes priority.
    if(!m.gain[i]&&std::abs((z.kick-r.kick)-(z.snare-r.snare))>=1.5){
        if(s.mode&Kick)a.kick=persistent(&Section::kick,1.25,1.5);
        if(s.mode&Snare)a.snare=persistent(&Section::snare,1.25,1.5);
    }
    return a;
}
// Track low-frequency energy on a fast and a slow time scale. Re-arm on
// new attacks. Never apply the cut before the protected onset has elapsed.
struct Decay {
    double fast=0,slow=0,age=1,step=0,up=0,down=0;
    void prepare(double hz){
        fast=slow=0;age=1;step=1/hz;
        up=-std::expm1(-step/.003);down=-std::expm1(-step/.065);
    }
    double weight(double low){
        double power=low*low;
        fast+=up*(power-fast);slow+=down*(power-slow);
        if(fast>2.6*slow && fast>1e-6)age=0;
        age+=step;
        double u=std::clamp(std::min((age-.040)/.035,(.23-age)/.055),0.,1.);
        return u*u*(3-2*u);
    }
};
struct Processor {
    Filter bass{48000,65,1.3};
    Decay decay;
    Filter drum{48000,190,2.7};
    double bodyPower=0,lowPower=0,total=0,smooth=0;
    void clear(double hz){
        bass=Filter(int(hz),65,1.3);drum=Filter(int(hz),190,2.7);
        body=Filter(int(hz),320,2);snap=Filter(int(hz),3300,1.3);
        decay.prepare(hz);
        bodyPower=lowPower=total=0;smooth=-std::expm1(-1/(.012*hz));
    }
    Filter body{48000,320,2}, snap{48000,3300,1.3};
    double next=0,rate=0;
    // Retain coefficients only. No old map, sample buffer or allocation is
    // needed to retarget a ramp while the strength slider is being dragged.
    int mode=0,ref=0,remaining=0;
    float amount=0;
    double gain=1;
    Move current{};
    bool filtering=false;
    std::array<uint8_t,maxSections> keep{};
    void reset(){rate=0;remaining=0;filtering=false;current={};gain=1;}
    void process(const Settings& s,double hz,double pos,float* l,float* r,unsigned n,bool live=false){
        if(!n)return;
        if(!s.map.count){reset();return;}
        if(hz!=rate||std::abs(next-pos)>2)reset();
        if(live && rate && (mode!=s.mode||amount!=s.amount||ref!=s.map.ref||keep!=s.keep))
            remaining=int(std::round(.010*hz));
        mode=s.mode;amount=s.amount;ref=s.map.ref;keep=s.keep;
        rate=hz;next=pos+n;
        bool colour=(s.mode&1)&&(s.mode&Options)&&s.amount;
        if(!remaining&&(!(s.mode&3)||!s.amount)){
            current={};gain=1;filtering=false;return;
        }
        bool runFilters=colour||(remaining&&filtering);
        if(runFilters&&!filtering)clear(hz);
        filtering=runFilters;
        int prev=-1;
        Move a;
        auto mix=[&](double change){return std::expm1(change*s.amount*.11512925464970229);};
        for(unsigned j=0;j<n;j++){
            double t=(pos+j)/hz-s.map.offset;
            if(!(t>=0 && t<s.map.seconds)){
                gain=1;current={};remaining=0;
                continue;
            }
            double g=s.factor(t);

            int i=int(t/span);
            if(colour&&i!=prev){
                auto p=plan(s,i);
                a={mix(p.box),mix(p.crack),mix(p.side),mix(p.tail),mix(p.kick),mix(p.snare)};
                prev=i;
            }
            if(remaining>0){
                auto approach=[&](double& value,double target){value+=(target-value)/remaining;};
                approach(gain,g);
                approach(current.box,a.box);approach(current.crack,a.crack);
                approach(current.kick,a.kick);approach(current.snare,a.snare);
                approach(current.tail,a.tail);approach(current.side,a.side);
                --remaining;
            }else{gain=g;current=a;}
            g=gain;
            if(!runFilters){l[j]*=g;r[j]*=g;continue;}
            double x=l[j],y=r[j],mid=(x+y)*.5,side=(x-y)*.5;
            if(!std::isfinite(mid)){clear(hz);continue;}
            double eq=body.sample(mid)*current.box+snap.sample(mid)*current.crack;
            double low=bass.sample(mid);
            double resonance=drum.sample(mid);
            lowPower+=smooth*(low*low-lowPower);
            bodyPower+=smooth*(resonance*resonance-bodyPower);
            total+=smooth*(mid*mid-total);
            // Crossfade through a neutral zone for simultaneous or ambiguous hits.
            double normal=std::max(1e-6,total);
            double kick=std::clamp((lowPower-3*bodyPower)/normal*2.,0.,1.);
            double snare=std::clamp((bodyPower-1.2*lowPower)/normal*2.,0.,1.);
            double late=decay.weight(low);
            eq+=low*(late*current.tail+(1-late)*kick*current.kick)+resonance*snare*current.snare;
            double u=std::clamp(std::min(t-i*span,std::min(s.map.seconds,double((i+1)*span))-t)/.65,0.,1.);
            double fade=u*u*(3-2*u);
            double dl=fade*(eq+current.side*side),dr=fade*(eq-current.side*side);
            // Scale only the wet difference, identically on both channels.
            double cap=std::max({.891250938/g,std::abs(x),std::abs(y)});
            double wet=1;
            if(std::abs(x+dl)>cap)wet=std::min(wet,(std::copysign(cap,dl)-x)/dl);
            if(std::abs(y+dr)>cap)wet=std::min(wet,(std::copysign(cap,dr)-y)/dr);
            l[j]=(x+dl*wet)*g;r[j]=(y+dr*wet)*g;
        }
    }
};
}
