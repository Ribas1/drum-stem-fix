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
    void select(int index) {
        if(index<0||index>=count) return;
        ref=index;
        double before=0,after=0;
        for(int i=0;i<count;i++) {
            Delta d=compare(stats[i],stats[ref]);
            double room=std::max(0.,-1.-db(double(stats[i].peak)*stats[i].peak));
            gain[i]=d.level && std::abs(d.drift)>=.75 ?
                std::clamp(-d.drift,-3.,std::min(room,3.)) : 0.;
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
    // Choose the earliest sufficiently populated section near the median level.
    std::vector<double> levels;
    for(auto& z:v) if(z.usable()) levels.push_back((z.kick+z.snare)/2);
    double target=median(levels);
    int best=0;
    for(int i=0;i<m.count;i++) {
        if(levels.empty()) { if(v[i].peak>v[best].peak) best=i; continue; }
        if(!v[i].usable()) continue;
        if(!v[best].usable() || std::abs((v[i].kick+v[i].snare)/2-target)<
                                std::abs((v[best].kick+v[best].snare)/2-target)) best=i;
        if(std::abs((v[i].kick+v[i].snare)/2-target)<.45) {best=i;break;}
    }
    m.select(best);
    if(!m.valid()) throw std::invalid_argument("Invalid analysis");
    return m;
}
}
