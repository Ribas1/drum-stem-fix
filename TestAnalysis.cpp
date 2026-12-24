#include "Analysis.hpp"
#include <cassert>
#include <cstdio>

int main() {
    for(int rate:{44100,48000}) {
        sf::Scan a(rate);
        for(int i=0;i<32*rate;i++) {
            double t=double(i%(rate/2))/rate;
            double f=i%(rate)<rate/2?65:190;
            float y=.5*std::sin(f*6.283185307*t)*exp(-t*24);
            if(i>=16*rate) y*=.5;
            a.add(y,i<24*rate?y:-y);
        }
        a.flush();
        auto v=sf::sections(a);
        assert(v.size()==4 && v[0].usable());
        auto stable=sf::compare(v[1],v[0]), drop=sf::compare(v[2],v[0]);
        assert(!stable.width && !stable.kick && !stable.snare && !stable.decay && std::abs(stable.drift)<.01);
        assert(drop.level && std::abs(drop.drift+6.0206)<.02);
        assert(sf::compare(v[3],v[0]).phase);
    }
    sf::Section peak;
    peak.peak=.88;assert(!peak.highPeak());
    peak.peak=1;assert(peak.highPeak()&&peak.peakDB()==0);
    peak.correlation=-.8;assert(!peak.monoRisk());
    peak.rms=-20;assert(peak.monoRisk());
    sf::Scan silent(48000);
    silent.add(0,0); silent.flush();
    assert(!sf::sections(silent).front().usable());
    puts("PASS analysis");
}
