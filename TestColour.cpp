#include "Colour.hpp"
#include <cassert>
#include <cstdio>
using namespace sf;
int main(){
    Settings s;
    s.mode=1|Tone|Width;s.amount=1;
    auto& m=s.map;
    m.count=3;m.seconds=24;
    for(int i=0;i<3;i++){
        auto& z=m.stats[i];z.kicks=z.snares=8;z.rms=-20;z.correlation=.8;
        z.crack=z.box=i?-8:-14;z.width=i?-18:-12;
    }
    auto p=plan(s,1);
    assert(p.side==2&&p.box==-1.5&&p.crack==-1.5);
    assert(!plan(s,0).side);
    m.stats[2].snares=0;assert(!plan(s,1).box);
    m.stats[2].snares=8;m.stats[1].correlation=-.2;assert(!plan(s,1).side);
    m.stats[1].correlation=.8;
    for(int hz:{44100,48000,96000}){
        {
            s.mode=Tail|1;
            for(int i=0;i<3;i++){m.stats[i].tails=8;m.stats[i].tail=i?-4:-12;}
            assert(plan(s,1).tail==-3&&plan(s,0).tail==0);
            Processor fx;
            double post=0,pre=0;
            for(int j=0;j<hz;j++){
                double t=(j%(hz/2))/double(hz);
                float x=.5*std::sin(6.283185307*65*t)*std::exp(-t*10),l=x,r=x;
                fx.process(s,hz,10*hz+j,&l,&r,1);
                if(t<.04||t>.32)assert(l==x&&l==r);
                if(t>.11&&t<.16){post+=l*l;pre+=x*x;}
            }
            assert(db(post/pre)<-1.5);
            float l=.25,r=.25;fx.process(s,hz,12*hz,&l,&r,1);assert(l==.25);
        }
        for(int f:{320,3300}){
            Processor dsp;
            double power=0,original=0;
            s.mode=1|Tone;
            for(int j=0;j<hz;j++){
                float l=.2*sin(6.283185307*f*j/hz),r=l;
                original+=l*l;
                dsp.process(s,hz,10*hz+j,&l,&r,1);
                assert(l==r);power+=l*l;
            }
            assert(std::abs(db(power/original)+1.5)<.1);
        }
        for(int hzBand:{65,190}){
            for(int i=0;i<3;i++){
                m.stats[i].kick=i?-13:-17;
                m.stats[i].snare=i?-24:-20;
            }
            s.mode=1|Kick|Snare;
            assert(plan(s,1).kick==-1.5&&plan(s,1).snare==1.5);
            m.gain[1]=1;assert(!plan(s,1).kick&&!plan(s,1).snare);m.gain[1]=0;
            Processor fx;double pre=0,post=0;
            for(int j=0;j<hz;j++){
                float l=.2*sin(6.283185307*hzBand*j/hz),r=l;pre+=l*l;
                fx.process(s,hz,10*hz+j,&l,&r,1);
                post+=l*l;
            }
            assert(hzBand==65?db(post/pre)<-1:db(post/pre)>1);
        }
        Processor dsp;
        for(int mode:{0,1,4,8,9,13}){
            s.mode=mode;float l=.3,r=.1;
            dsp.process(s,hz,10*hz,&l,&r,1);
            if(mode==9){assert(std::abs(l+r-.4)<1e-6);assert(std::abs(20*log10((l-r)/.2)-2)<.01);}
            if(mode<9)assert(l==.3f&&r==.1f);
            l=.89;r=-.89;dsp.process(s,hz,11*hz,&l,&r,1);
            assert(std::max(std::abs(l),std::abs(r))<.89126);
        }
    }
    for(int hz:{44100,48000,96000}){
        Settings live=s;live.mode=0;live.map.gain[1]=-3;
        Processor fx;
        double pos=10*hz;
        float last=.4;
        auto step=[&](){
            float l=.4,r=.1;
            fx.process(live,hz,pos++,&l,&r,1,true);
            assert(std::abs(l-last)<.001);last=l;
        };
        step();live.mode=1|Width;
        for(int i=0;i<hz/100;i++)step();
        assert(last<.33);
        live.amount=.3;
        for(int i=0;i<30;i++)step();
        live.mode=0;
        for(int i=0;i<hz/100;i++)step();
        assert(last==.4f);
        live.mode=1;
        float l=.4,r=.1;
        fx.process(live,hz,11*hz,&l,&r,1,true);
        assert(std::abs(l-.4*std::pow(10.,-.9/20))<1e-6);
    }
    puts("PASS persistent EQ, width, mono sum, headroom and dry controls");
}
