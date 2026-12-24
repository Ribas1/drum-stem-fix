#pragma once
#import <AVFoundation/AVFoundation.h>
#include "Colour.hpp"
#include <atomic>
#include <memory>

namespace sf {
struct Job {
    std::atomic<bool> cancel{false};
    std::atomic<int> progress{0};
    Settings result{};
    NSString *error=nil;
    int64_t length=0;
    double rate=0;
    // The destination is exclusively owned by the caller and must be new.
    bool run(NSURL *src,NSURL *dest=nil) {
        NSError *err=nil;
        AVAudioFile *input=[[AVAudioFile alloc] initForReading:src error:&err];
        if(!input){error=err.localizedDescription?:@"Cannot read audio";return false;}
        auto format=input.processingFormat;
        auto ch=format.channelCount;
        int64_t frames=input.length;
        double hz=format.sampleRate;
        if(!frames||frames<0||!(hz>=16000 && hz<=192000)||hz!=int(hz)||int(hz)%100||
           (ch!=1&&ch!=2)||frames>hz*maxSections*span) {
            error=@"Choose mono or stereo audio up to 30 minutes at a standard sample rate.";return false;
        }
        AVAudioFile *output=nil;
        if(dest) {
            if(frames!=length||hz!=rate||!result.map.valid()) {
                error=@"Source changed. Analyse again.";return false;
            }
            NSDictionary *params=@{AVFormatIDKey:@(kAudioFormatLinearPCM), AVSampleRateKey:@(hz),
                AVNumberOfChannelsKey:@(ch),AVLinearPCMIsFloatKey:@YES,AVLinearPCMBitDepthKey:@32,
                AVLinearPCMIsBigEndianKey:@NO,AVLinearPCMIsNonInterleaved:@NO};
            output=[[AVAudioFile alloc] initForWriting:dest settings:params error:&err];
            if(!output){error=err.localizedDescription?:@"Cannot write WAV";return false;}
        }
        length=frames;rate=hz;
        Scan scan{int(hz)};
        Processor dsp; auto settings=result;settings.mode=(settings.mode&Options)|1;
        std::vector<float> mono(8192);
        auto buf=[[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:8192];
        if(!buf||!buf.floatChannelData||format.isInterleaved){error=@"Unsupported PCM layout";return false;}
        int64_t cursor=0;
        while(cursor<frames && !cancel) @autoreleasepool {
            if(![input readIntoBuffer:buf frameCount:std::min<int64_t>(8192,frames-cursor) error:&err]||
               !buf.frameLength){error=err.localizedDescription?:@"Incomplete audio file";return false;}
            auto planes=buf.floatChannelData;
            if(dest){
                if(ch==1)std::copy_n(planes[0],buf.frameLength,mono.data());
                dsp.process(settings,hz,cursor,planes[0],ch==1?mono.data():planes[1],buf.frameLength);
            }else for(UInt32 i=0;i<buf.frameLength;i++)scan.add(planes[0][i],planes[ch-1][i]);
            if(dest&&![output writeFromBuffer:buf error:&err]){error=err.localizedDescription?:@"Write failed";return false;}
            cursor+=buf.frameLength;
            progress=int(100*cursor/frames);
        }
        if(cancel){error=@"Cancelled";return false;}
        if(!dest){scan.flush();result.map=build(scan,frames);result.keep={};}
        return true;
    }
    bool process(NSURL *src,NSURL *dest=nil) {
        @try {
            try {return run(src,dest);}
            catch(const std::exception&){error=@"Unable to analyse this file.";return false;}
        } @catch(NSException *exception){error=exception.reason;return false;}
    }
};
}
