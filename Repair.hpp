#pragma once
#include "Analysis.hpp"
#include <cstdint>

namespace sf {
constexpr int columns=900;
struct Map {
    int count=0, ref=0;
    double seconds=0, offset=0;
    Section stats[maxSections]{};
    float peaks[columns]{};
    float gain[maxSections]{}; // dB, full strength
    float match=0;
    bool valid() const {
        if(count<1||count>maxSections||ref<0||ref>=count||
           !(seconds>(count-1)*span && seconds<=count*span) ||
           !(std::abs(offset)<=86400) || !(std::abs(match)<=3)) return false;
        for(int i=0;i<count;i++) {
            const auto& z=stats[i];
            if(!(std::abs(gain[i])<=3 && z.peak>=0 && std::isfinite(z.peak))) return false;
            for(double d:{z.rms,z.width,z.correlation,z.kick,z.snare,z.crack,z.box,z.tail})
                if(!std::isfinite(d)) return false;
        }
        for(float p:peaks) if(!std::isfinite(p)||p<0) return false;
        return true;
    }
    void select(int index,const uint8_t* keep=nullptr) {
        if(index<0||index>=count) return;
        ref=index;
        double before=0,after=0;
        for(int i=0;i<count;i++) {
            Delta d=compare(stats[i],stats[ref]);
            double room=std::max(0.,-1.-db(double(stats[i].peak)*stats[i].peak));
            // Beyond twice the smaller measured deviation, the more stable
            // family would end up farther from its reference than it started.
            double nearest=std::min(std::abs(stats[i].kick-stats[ref].kick),
                                    std::abs(stats[i].snare-stats[ref].snare));
            double limit=std::min(3.,2.*nearest);
            gain[i]=(!keep||!keep[i]) && d.level && std::abs(d.drift)>=.75 ?
                std::clamp(-d.drift,-limit,std::min(room,limit)) : 0.;
            double energy=std::pow(10.,stats[i].rms/10)*std::min(double(span),seconds-i*span);
            before+=energy; after+=energy*std::pow(10.,gain[i]/10.);
        }
        // Approximate whole-track level compensation for audition only.
        match=std::clamp(db(before)-db(after),-3.,3.);
    }
    double correction(double t) const {
        if(!(t>=0 && t<seconds)) return 0;
        int i=int(t/span);
        if(i>=count) return 0;
        double g=gain[i];
        if(!g) return 0;
        // A shared boundary never exceeds the smaller adjacent correction.
        auto joint=[&](int j) {
            if(j<0||j>=count||gain[j]*g<=0) return 0.;
            return std::abs(gain[j])<std::abs(g)?double(gain[j]):g;
        };
        double start=i*span, end=std::min(start+span,seconds);
        double fade=std::min(.65,(end-start)*.5);
        bool first=t-start<fade;
        double u=std::min(1.,(first?t-start:end-t)/fade);
        double from=joint(i+(first?-1:1));
        return from+(g-from)*u*u*(3-2*u);
    }
    double factor(double t,double amount,bool matched=false) const {
        if(!amount||!(t>=0 && t<seconds)) return 1.;
        double g=correction(t);
        if(matched) {
            // Never boost the louder audition path above its original target.
            g+=std::min(0.f,match);
        }
        return g==0?1.:std::pow(10.,amount*g/20.);
    }
};
inline int chooseReference(const std::vector<Section>& v){
    // Select a real passage near the typical levels of BOTH hit families.
    // Avoid a loud kick and a weak snare cancelling in an averaged score.
    std::vector<double> kicks,snares;
    for(auto& z:v)if(z.usable()){
        kicks.push_back(z.kick);snares.push_back(z.snare);
    }
    const double k=median(kicks),s=median(snares);
    int best=0;
    double score=1e20;
    for(int i=0;i<int(v.size());i++){
        auto& z=v[i];
        if(kicks.empty()){if(z.peak>v[best].peak)best=i;continue;}
        if(!z.usable())continue;
        double distance=std::hypot(z.kick-k,z.snare-s);
        // Prefer earlier established grooves over sparse fills and an outro
        // with similar levels but an already changed kit.
        distance+=.35*(4./z.kicks+3./z.snares)+2.*i/v.size();
        if(distance<score){score=distance;best=i;}
    }
    return best;
}
inline Map build(const Scan& a,int64_t frames) {
    auto v=sections(a);
    if(v.empty()||frames<1||(frames-1)/a.step+1!=int64_t(a.frames.size()))
        throw std::invalid_argument("Incomplete audio");
    Map m{};
    m.count=int(v.size()); m.seconds=double(frames)/a.rate;
    std::copy(v.begin(),v.end(),m.stats);
    for(size_t i=0;i<a.frames.size();i++) {
        auto& p=m.peaks[i*columns/a.frames.size()];
        p=std::max(p,a.frames[i].peak);
    }
    m.select(chooseReference(v));
    if(!m.valid()) throw std::invalid_argument("Invalid analysis");
    return m;
}
}
