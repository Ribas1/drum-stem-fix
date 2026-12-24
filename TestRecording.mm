#import <AVFoundation/AVFoundation.h>
#include "Colour.hpp"
#include <cstdio>
#include <cassert>

// No audio leaves memory. Compare each passage to itself, never to a
// different performance with potentially deliberate changes in dynamics.
struct Result {
    int used=0,changed=0,worse=0;
    double raw=0,residual=0;
    void add(double in,double out){
        used++;changed+=std::abs(in-out)>.01;
        worse+=std::abs(out)>std::abs(in)+.01;
        raw+=std::abs(in);residual+=std::abs(out);
    }
    void report(const char* label)const{
        printf("%s  n=%d  changed=%d  worse=%d",label,used,changed,worse);
        if(used)printf("  mean absolute error %.3f -> %.3f dB",raw/used,residual/used);
        puts("");
    }
};
static void test(int rate,float* left,float* right,double level,double width,Result& result){
    unsigned n=rate*sf::span;
    sf::Scan scan(rate);
    std::vector<float> l(n),r(n);
    double gain=pow(10.,level/20.),trim=pow(10.,width/20.);
    for(unsigned i=0;i<n;i++){
        scan.add(left[i],right[i]);
        double mid=(left[i]+right[i])*.5,side=(left[i]-right[i])*.5;
        l[i]=gain*(mid+side*trim);r[i]=gain*(mid-side*trim);
    }
    for(int pass=0;pass<2;pass++)for(unsigned i=0;i<n;i++)scan.add(l[i],r[i]);
    scan.flush();
    sf::Settings conf;
    conf.map=sf::build(scan,3*n);
    conf.map.select(0);
    if(!conf.map.stats[0].usable())return;
    if(width && conf.map.stats[0].width<-32)return;
    conf.amount=.7;conf.mode=1|sf::Options;
    sf::Processor processor;
    processor.process(conf,rate,n,l.data(),r.data(),n);
    double ref=0,wet=0;
    for(unsigned i=rate;i<n-rate;i++){
        double x=width?left[i]-right[i]:left[i]+right[i];
        double y=width?l[i]-r[i]:l[i]+r[i];
        ref+=x*x;wet+=y*y;
        assert(std::isfinite(y));
        if(!width&&!level)assert(std::abs(l[i]-left[i])<1e-6&&std::abs(r[i]-right[i])<1e-6);
    }
    if(ref>1e-10)result.add(width?width:level,sf::db(wet/ref));
}
int main(int argc,char** argv){@autoreleasepool{
    if(argc!=2)return 2;
    auto input=[[AVAudioFile alloc] initForReading:[NSURL fileURLWithPath:@(argv[1])] error:nullptr];
    auto format=input.processingFormat;
    int rate=format.sampleRate;
    if(!input||format.channelCount!=2||rate<16000||rate>192000||rate%100||rate!=format.sampleRate)return 2;
    auto buf=[[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:rate*sf::span];
    Result control,loud,quiet,narrow,wide,small;
    while(input.length-input.framePosition>=rate*sf::span){
        if(![input readIntoBuffer:buf error:nullptr]||buf.frameLength!=buf.frameCapacity)return 1;
        auto check=[&](double gain,double side,Result& result){
            test(rate,buf.floatChannelData[0],buf.floatChannelData[1],gain,side,result);
        };
        check(0,0,control);check(2,0,loud);check(-2,0,quiet);
        check(0,-4,narrow);check(0,4,wide);check(0,2,small);
    }
    control.report("clean");loud.report("level +2");quiet.report("level -2");
    narrow.report("side -4");wide.report("side +4");small.report("side +2");
    return !control.used||control.changed||loud.worse||quiet.worse||narrow.worse||wide.worse||small.worse;
}}
