#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <string>

namespace sf {
constexpr int span = 8, maxSections = 225;
inline double db(double power) { return 10 * std::log10(std::max(1e-14, power)); }
struct Frame {
    double power=0, side=0, cross=0, left=0, right=0, low=0, body=0, bright=0, mid=0;
    float peak=0;
};
struct Filter {
    double a=0, b=0, c=0, x=0, y=0;
    Filter(int rate, int hz, double q) {
        double w=6.28318530718*hz/rate, alpha=sin(w)/(2*q);
        a=alpha/(1+alpha); b=2*cos(w)/(1+alpha); c=(alpha-1)/(1+alpha);
    }
    double sample(double input) {
        double v=a*input+x;
        x=b*v+y; y=c*v-a*input;
        return v;
    }
    double process(double input) { double v=sample(input);return v*v; }
};
struct Scan {
    int rate, step, count=0;
    Frame block{};
    Filter low, body, bright, mid;
    std::vector<Frame> frames;
    explicit Scan(int r):rate(r),step(r/100),low(r,65,1.3),body(r,190,2.7),
        bright(r,3300,1.3),mid(r,320,2) {
        if(r<16000 || r>192000 || r%100) throw std::invalid_argument("Unsupported sample rate");
    }
    void add(float l,float r) {
        if(!std::isfinite(l)||!std::isfinite(r)) throw std::invalid_argument("Non-finite PCM");
        double m=(double(l)+r)*.5, s=(double(l)-r)*.5;
        block.power+=m*m+s*s; block.side+=s*s; block.cross+=double(l)*r;
        block.left+=double(l)*l; block.right+=double(r)*r;
        block.peak=std::max({block.peak,std::abs(l),std::abs(r)});
        block.low+=low.process(m); block.body+=body.process(m);
        block.bright+=bright.process(m); block.mid+=mid.process(m);
        if(++count==step) flush();
    }
    void flush() {
        if(!count) return;
        if(frames.size()>=maxSections*span*100) throw std::length_error("Maximum length is 30 minutes");
        frames.push_back(block); block={}; count=0;
    }
};
struct Section {
    float peak=0;
    double rms=-140, width=-140, correlation=0, kick=-140, snare=-140, crack=0, box=0, tail=0;
    int kicks=0,snares=0,tails=0;
    double peakDB() const {return db(double(peak)*peak);}
    bool highPeak() const {return peak>=.89125094f;}
    bool monoRisk() const {return rms>=-65&&correlation<-.1;}
    bool usable() const { return kicks>=4 && snares>=3; }
};
inline double median(std::vector<double>& v) {
    if(v.empty()) return -140;
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])*.5;
}
// 10 ms features. Separate attack families by their strongest low resonance.
// These are acoustic proxies, not instrument labels.
inline std::vector<Section> sections(const Scan& a) {
    const auto& f=a.frames;
    int n=int(f.size());
    std::vector<Section> out;
    int last=-10;
    for(int start=0;start<n;start+=100*span) {
        int end=std::min(n,start+100*span);
        Section z;
        double p=0,w=0,l=0,r=0,x=0;
        std::vector<double> kicks,snares,crack,box,tail;
        for(int i=start;i<end;i++) {
            const auto& v=f[i];
            p+=v.power; w+=v.side; l+=v.left; r+=v.right; x+=v.cross;
            z.peak=std::max(z.peak,v.peak);
            if(i-last<7 || i+8>n || v.peak<.004) continue;
            double prior=0;
            for(int j=std::max(0,i-3);j<i;j++) prior+=f[j].power/3;
            if(v.power<prior*2.8 || v.power<a.step*1e-6) continue;
            double lo=0,bo=0,hi=0,md=0,energy=0;
            for(int j=i;j<i+8;j++){
                lo+=f[j].low; bo+=f[j].body; hi+=f[j].bright; md+=f[j].mid; energy+=f[j].power;
            }
            if(energy<=0) continue;
            double level=db(energy/(a.step*8));
            if(lo>bo*3 && lo>energy*.18) {
                kicks.push_back(level); box.push_back(db(md/energy));
                if(i+15<=n) {
                    double decay=0;
                    for(int j=i+9;j<i+15;j++) decay+=f[j].low;
                    tail.push_back(db(decay*8/(6*lo)));
                }
            } else if(bo>lo*.8 && bo>energy*.12) {
                snares.push_back(level); crack.push_back(db(hi/energy));
            } else continue;
            last=i;
        }
        z.rms=db(p/((end-start)*a.step));
        z.width=db(w/std::max(p,1e-20)); z.correlation=x/std::max(1e-20,sqrt(l*r));
        z.kicks=int(kicks.size()); z.snares=int(snares.size()); z.tails=int(tail.size());
        z.kick=median(kicks); z.snare=median(snares); z.crack=median(crack);
        z.box=median(box); z.tail=median(tail);
        out.push_back(z);
    }
    return out;
}
struct Delta {
    bool level=false, width=false, snare=false, kick=false, decay=false, phase=false;
    double drift=0;
};
inline Delta compare(const Section& z,const Section& ref) {
    Delta d;
    if(z.rms < -65 || ref.rms < -65) return d;
    double k=z.kick-ref.kick,s=z.snare-ref.snare;
    d.level=z.usable() && ref.usable() && k*s>0 && std::abs(k-s)<=2;
    if(d.level) d.drift=(k+s)*.5;
    d.width=std::abs(z.width-ref.width)>=4 && std::max(z.width,ref.width)>-40;
    d.snare=z.snares>=3 && ref.snares>=3 && std::abs(z.crack-ref.crack)>=3;
    d.kick=z.kicks>=4 && ref.kicks>=4 && std::abs(z.box-ref.box)>=4;
    d.decay=z.tails>=4 && ref.tails>=4 && std::abs(z.tail-ref.tail)>=4;
    d.phase=z.correlation<-.1;
    return d;
}
}
