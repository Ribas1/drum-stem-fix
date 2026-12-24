#include "Repair.hpp"
#include <cassert>
#include <cstdio>

int main() {
    std::vector<sf::Section> candidates(6);
    for(auto& z:candidates){z.kick=-16;z.snare=-20;z.kicks=14;z.snares=7;}
    candidates[0].kick+=3;candidates[0].snare-=3;
    candidates[1].snares=1;
    assert(sf::chooseReference(candidates)==2);
    for(auto& z:candidates)z.snares=0;
    candidates.back().peak=.8;
    assert(sf::chooseReference(candidates)==5);
    sf::Map proposed;
    proposed.count=2;proposed.seconds=16;
    for(int i=0;i<2;i++){
        auto& z=proposed.stats[i];z.kicks=10;z.snares=5;
        z.rms=-20;z.kick=-20;z.snare=-20;z.peak=.2;
    }
    for(int k=-40;k<=40;k++)for(int s=-40;s<=40;s++){
        double kick=k*.1,snare=s*.1;
        proposed.stats[1].kick=-20+kick;proposed.stats[1].snare=-20+snare;
        proposed.select(0);
        double g=proposed.gain[1];
        assert(std::abs(kick+g)<=std::abs(kick)+1e-6);
        assert(std::abs(snare+g)<=std::abs(snare)+1e-6);
        if(k*s<=0||std::abs(k-s)>20)assert(g==0);
        if(k==s&&std::abs(k)>=8)assert(std::abs(g+std::clamp(kick,-3.,3.))<1e-6);
    }
    sf::Scan scan(48000);
    for(int i=0;i<32*48000;i++) {
        double t=(i%24000)/48000.;
        double wave=.45*sin((i%48000<24000?65:190)*t*6.283185307)*exp(-t*24);
        double gain=i<8*48000?1:i<16*48000?pow(10.,-.1):i<24*48000?pow(10.,.1):0;
        scan.add(wave*gain,wave*gain*.8);
    }
    scan.flush(); auto m=sf::build(scan,32*48000); m.select(0);
    assert(m.valid()&&m.gain[0]==0&&m.gain[3]==0);
    assert(std::abs(m.correction(12)-2)<.01 && std::abs(m.correction(20)+2)<.01);
    assert(m.factor(-1,1)==1 && m.factor(35,1)==1 && m.factor(12,0)==1);
    for(double t=.001;t<32;t+=.001)
        assert(std::abs(m.correction(t)-m.correction(t-.001))<.01);
    m.stats[1].peak=.99; m.select(0); assert(m.gain[1]==0);
    m.stats[1].peak=.2; m.stats[1].snare=m.stats[0].snare+2;
    m.select(0); assert(m.gain[1]==0);
    m.gain[1]=NAN; assert(!m.valid());
    puts("PASS gain, fade, silence, opposing hits, bypass and headroom");
}
