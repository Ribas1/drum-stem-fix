#import <Cocoa/Cocoa.h>
#import <AudioUnit/AUCocoaUIView.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include "AudioFile.hpp"

namespace {
NSColor *color(unsigned rgb) {
    return [NSColor colorWithRed:(rgb>>16)/255. green:((rgb>>8)&255)/255. blue:(rgb&255)/255. alpha:1];
}
constexpr int pale=0xe6edf7,muted=0x9fafc5,mint=0x5ce1c3,amber=0xffbc74;
void label(NSString *string,CGFloat x,CGFloat y,CGFloat size,int c=muted,bool bold=false) {
    NSFont *font=[NSFont systemFontOfSize:size weight:bold?NSFontWeightSemibold:NSFontWeightRegular];
    [string drawAtPoint:NSMakePoint(x,y) withAttributes:@{NSFontAttributeName:font,NSForegroundColorAttributeName:color(c)}];
}
void box(CGFloat x,CGFloat y,CGFloat w,CGFloat h,int c,CGFloat radius=0) {
    [color(c) setFill];
    [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x,y,w,h) xRadius:radius yRadius:radius] fill];
}
NSString *clockText(double t) {
    int s=int(std::max(0.,t));
    return [NSString stringWithFormat:@"%02d:%02d",s/60,s%60];
}
NSString *notes(const sf::Map& m,int i) {
    const auto& z=m.stats[i];const auto& r=m.stats[m.ref];

    auto d=sf::compare(z,r);
    NSMutableArray *tags=[NSMutableArray array];
    if(z.highPeak())[tags addObject:z.peak>=1?@"At or above 0 dBFS":@"Low headroom"];
    if(z.monoRisk())[tags addObject:@"Check mono"];
    if(z.rms < -65)[tags addObject:@"Quiet or silent"];
    if(i==m.ref)[tags addObject:z.usable()?@"Reference":@"Reference • sparse hits"];
    if(std::abs(d.drift)>=.75)[tags addObject:d.drift>0?@"Louder":@"Quieter"];
    double bound=2*std::min(std::abs(z.kick-r.kick),std::abs(z.snare-r.snare));
    if(m.gain[i]&&std::abs(d.drift)>bound&&std::abs(std::abs(m.gain[i])-bound)<1e-5)
        [tags addObject:std::abs(z.kick-r.kick)<std::abs(z.snare-r.snare)?@"Protect kick":@"Protect snare"];
    if(d.snare)[tags addObject:z.crack>r.crack?@"Brighter snare":@"Darker snare"];
    if(d.kick)[tags addObject:z.box>r.box?@"More kick mids":@"Less kick mids"];
    if(d.decay)[tags addObject:z.tail>r.tail?@"Longer bass tail":@"Shorter bass tail"];
    if(d.width)[tags addObject:z.width>r.width?@"Wider":@"Narrower"];

    if(!tags.count) return z.usable()?@"No large shift":@"Sparse hits";
    return [tags componentsJoinedByString:@"  ·  "];
}
}
@interface SFPane : NSView <NSTextFieldDelegate>
- (instancetype)initWithUnit:(AudioUnit)unit;
- (void)loadStem:(NSURL*)url;
@end

@implementation SFPane {
    AudioUnit unit;
    sf::Settings config,previous;
    bool undoable;
    int first,selected;
    double position;
    NSURL *source;
    NSDate *sourceDate;
    int64_t length;
    double rate;
    NSString *status;
    std::shared_ptr<sf::Job> active;
    NSTimer *timer;
    NSButton *loadButton,*exportButton,*referenceButton,*undoButton,*matchButton,*copyButton,*keepButton,*tone,*width,*tail,*kick,*snare;
    NSSegmentedControl *mode;
    NSSlider *strength;
    bool tracking, listening;
}
- (BOOL)isFlipped { return YES; }
- (NSButton*)button:(NSString*)title x:(int)x y:(int)y w:(int)buttonWidth action:(SEL)action {
    NSButton *button=[NSButton buttonWithTitle:title target:self action:action];
    button.frame=NSMakeRect(x,y,buttonWidth,32);
    button.bezelStyle=NSBezelStyleRounded;
    [self addSubview:button];return button;
}
- (instancetype)initWithUnit:(AudioUnit)audio {
    self=[super initWithFrame:NSMakeRect(0,0,860,624)];
    if(!self)return nil;
    self.appearance=[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    unit=audio;position=-1;
    status=@"Open the full dry drum stem or drop it here.";
    if(unit){
        UInt32 bytes=sizeof(config);
        if(AudioUnitGetProperty(unit,sf::settingsID,0,0,&config,&bytes))config={};
        status=config.map.count?@"Restored track analysis • replay with Repair to audition.":@"Ready   •   Position Logic at the start of the passage and turn Cycle off.";
    }
    selected=config.map.ref; first=std::max(0,selected-3);
    loadButton=[self button:@"Open stem…" x:590 y:16 w:120 action:@selector(open:)];
    exportButton=[self button:@"Export WAV…" x:710 y:16 w:130 action:@selector(save:)];
    if(unit){
        loadButton.action=exportButton.action=@selector(trackAction:);
        loadButton.bezelColor=color(0x127263);
        exportButton.title=@"Cancel";
    } else exportButton.bezelColor=color(0x127263);
    kick=[NSButton checkboxWithTitle:@"Kick" target:self action:@selector(change:)];
    snare=[NSButton checkboxWithTitle:@"Snare" target:self action:@selector(change:)];
    kick.frame=NSMakeRect(26,591,83,27);snare.frame=NSMakeRect(114,591,105,27);
    kick.toolTip=@"Adjust dominant bass around 65 Hz when kick and snare levels diverge.";
    snare.toolTip=@"Adjust dominant body around 190 Hz when kick and snare levels diverge.";
    [self addSubview:kick];[self addSubview:snare];
    tone=[NSButton checkboxWithTitle:@"Tone" target:self action:@selector(change:)];
    width=[NSButton checkboxWithTitle:@"Width" target:self action:@selector(change:)];
    tail=[NSButton checkboxWithTitle:@"Tail" target:self action:@selector(change:)];
    tail.frame=NSMakeRect(318,18,76,27);
    tail.toolTip=@"Reduce prolonged low bass after kick attacks in sections with persistent excess decay.";
    [self addSubview:tail];
    tone.frame=NSMakeRect(398,18,81,27);width.frame=NSMakeRect(480,18,96,27);
    tone.toolTip=@"Reduce persistent midrange and brightness differences in the centre channel.";
    width.toolTip=@"Adjust side energy while preserving the mono sum.";
    [self addSubview:tone];[self addSubview:width];
    referenceButton=[self button:@"Use as reference" x:20 y:251 w:150 action:@selector(reference:)];
    keepButton=[self button:@"Keep original" x:366 y:251 w:134 action:@selector(protect:)];
    undoButton=[self button:@"Undo" x:172 y:251 w:70 action:@selector(undo:)];
    copyButton=[self button:@"Copy report" x:246 y:251 w:115 action:@selector(copyReport:)];
    [self button:@"‹" x:751 y:251 w:42 action:@selector(back:)];
    [self button:@"›" x:795 y:251 w:42 action:@selector(next:)];
    strength=[NSSlider sliderWithValue:config.amount minValue:0 maxValue:1 target:self action:@selector(change:)];
    strength.frame=NSMakeRect(22,565,218,25);strength.continuous=YES;
    [self addSubview:strength];
    if(unit){
        mode=[NSSegmentedControl segmentedControlWithLabels:@[@"Original",@"Repair"]
           trackingMode:NSSegmentSwitchTrackingSelectOne target:self action:@selector(change:)];
        mode.frame=NSMakeRect(276,559,187,34);
        mode.selectedSegment=config.mode%2; [self addSubview:mode];
        matchButton=[NSButton checkboxWithTitle:@"Match level" target:self action:@selector(change:)];
        matchButton.frame=NSMakeRect(475,562,122,28);
        matchButton.state=(config.mode&2)?NSControlStateValueOn:NSControlStateValueOff;
        [self addSubview:matchButton];
    } else [self registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
    if(unit)[self pollTrack];
    [self updateControls];return self;
}
- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [timer invalidate];timer=nil;
    if(self.window) {
        __weak SFPane *weak=self;
        timer=[NSTimer scheduledTimerWithTimeInterval:.15 repeats:YES block:^(NSTimer *t){
            SFPane *v=weak;
            if(!v){[t invalidate];return;}
            if(v->unit) {
                [v pollTrack];
                UInt32 size=sizeof(double);
                AudioUnitGetProperty(v->unit,sf::positionID,0,0,&v->position,&size);
            }
            if(v->active||v->unit)v.needsDisplay=YES;
        }];
    }
}
- (void)dealloc { [timer invalidate];if(active)active->cancel=true; }
- (BOOL)sendCommand:(sf::Command)command {
    return !AudioUnitSetProperty(unit,sf::commandID,0,0,&command,sizeof(command));
}
- (void)pollTrack {
    sf::Progress p;
    UInt32 bytes=sizeof(p);
    if(AudioUnitGetProperty(unit,sf::progressID,0,0,&p,&bytes))return;
    if(p.stage==sf::Idle && !tracking)return;
    tracking=p.stage==sf::Armed||p.stage==sf::Listening;
    switch(p.stage) {
        case sf::Armed:
            status=@"Armed   •   Press Play in Logic. Keep Cycle off and play through without seeking.";
            break;
        case sf::Listening:
            status=[NSString stringWithFormat:@"Listening   •   %@ captured    /    Stop in Logic or click Finish to review.",clockText(p.milliseconds*.001)];
            break;
        case sf::Complete:{
            sf::Map result;
            bytes=sizeof(result);
            if(AudioUnitGetProperty(unit,sf::resultID,0,0,&result,&bytes)||!result.valid()){
                status=@"Could not read the pass. Try again.";break;
            }
            bool audible=false;
            for(int i=0;i<result.count;i++)audible|=result.stats[i].peak>.0001f;
            if(!audible){status=@"No signal captured. Check the track and try again.";break;}
            config.map=result; config.keep={};config.mode&=sf::Options; undoable=false;
            mode.selectedSegment=0;matchButton.state=NSControlStateValueOff;
            selected=result.ref;first=selected;[self scroll:-3];
            status=[NSString stringWithFormat:@"Captured %@   •   %@   •   Replay with Repair to audition.",
                clockText(result.seconds),result.stats[result.ref].usable()?@"Analysis ready":@"Too few matching hits for gain repair"];
            [self publish];
            break;
        }
        case sf::Interrupted:
            status=@"Timeline jumped. Turn Cycle off and analyse one uninterrupted pass.";
            [self sendCommand:sf::Cancel];break;
        case sf::NoClock:
            status=@"No project position from the host. Check Logic playback and try again.";
            [self sendCommand:sf::Cancel];break;
        case sf::Idle:status=@"Analysis cancelled.";break;
    }
    listening=p.stage==sf::Listening;
    [self updateControls];
}
- (void)trackAction:(id)sender {
    if(!unit)return;
    sf::Command command=sender==exportButton?sf::Cancel:(tracking?sf::Finish:sf::Arm);
    if(![self sendCommand:command]){
        status=@"Could not start or finish the pass. Check the project sample rate.";self.needsDisplay=YES;return;
    }
    [self pollTrack];
}
- (void)updateControls {
    bool ready=config.map.count&&!active&&!tracking;
    tone.state=(config.mode&sf::Tone)?NSControlStateValueOn:NSControlStateValueOff;
    width.state=(config.mode&sf::Width)?NSControlStateValueOn:NSControlStateValueOff;
    tail.state=(config.mode&sf::Tail)?NSControlStateValueOn:NSControlStateValueOff;
    kick.state=(config.mode&sf::Kick)?NSControlStateValueOn:NSControlStateValueOff;
    snare.state=(config.mode&sf::Snare)?NSControlStateValueOn:NSControlStateValueOff;
    kick.enabled=snare.enabled=tail.enabled=tone.enabled=width.enabled=strength.enabled=mode.enabled=matchButton.enabled=copyButton.enabled=ready;
    exportButton.enabled=ready&&source;
    referenceButton.enabled=ready&&config.map.stats[selected].usable()&&selected!=config.map.ref;
    keepButton.enabled=ready&&selected!=config.map.ref;
    keepButton.title=ready&&config.keep[selected]?@"Allow repair":@"Keep original";
    undoButton.enabled=ready&&undoable;
    if(unit){
        loadButton.title=tracking?(listening?@"Finish":@"Armed…"):@"Analyse track";
        loadButton.enabled=!tracking||listening;
        exportButton.enabled=tracking;
    }else loadButton.title=active?@"Cancel":@"Open stem…";
    self.needsDisplay=YES;
}
- (void)publish {
    if(unit&&AudioUnitSetProperty(unit,sf::settingsID,0,0,&config,sizeof(config)))
        status=@"Host rejected settings • try reopening the insert";
    [self updateControls];
}
- (void)change:(id)sender {
    if(sender!=strength||!undoable||previous.amount==config.amount)previous=config;
    undoable=true;
    config.amount=strength.floatValue;
    config.mode=(tone.state==NSControlStateValueOn?sf::Tone:0)|(width.state==NSControlStateValueOn?sf::Width:0);
    if(kick.state==NSControlStateValueOn)config.mode|=sf::Kick;
    if(snare.state==NSControlStateValueOn)config.mode|=sf::Snare;
    if(tail.state==NSControlStateValueOn)config.mode|=sf::Tail;
    if(unit)config.mode+=int(mode.selectedSegment)+(matchButton.state==NSControlStateValueOn?2:0);
    [self publish];
}
- (void)protect:(id)sender {
    previous=config;undoable=true;
    config.toggle(selected);
    status=[NSString stringWithFormat:@"%@   •   %@",clockText(selected*sf::span),
        config.keep[selected]?@"Original preserved for this section.":@"Automatic repair enabled for this section."];
    [self publish];
}
- (void)reference:(id)sender {
    previous=config;undoable=true;
    config.reference(selected);[self publish];
}
- (void)undo:(id)sender {
    config=previous;undoable=false;status=@"Previous settings restored.";strength.floatValue=config.amount;
    mode.selectedSegment=config.mode%2;matchButton.state=(config.mode&2)?NSControlStateValueOn:NSControlStateValueOff;
    [self publish];
}
- (void)scroll:(int)step {
    first=std::clamp(first+step,0,std::max(0,config.map.count-7));self.needsDisplay=YES;
}
- (void)scrollWheel:(NSEvent*)e { if(e.scrollingDeltaY)[self scroll:e.scrollingDeltaY>0?-1:1]; }
- (void)next:(id)sender { [self scroll:7]; }
- (void)back:(id)sender { [self scroll:-7]; }
- (void)mouseDown:(NSEvent*)e {
    NSPoint pt=[self convertPoint:e.locationInWindow fromView:nil];
    if(!config.map.count||active||tracking)return;
    if(NSPointInRect(pt,NSMakeRect(30,89,800,134))){
        selected=std::min(config.map.count-1,int((pt.x-30)/800*config.map.seconds/sf::span));
        first=selected;[self scroll:-3];
    }else if(pt.y>=320&&pt.y<516&&int((pt.y-320)/28)+first<config.map.count)
        selected=first+int((pt.y-320)/28);
    [self updateControls];
}
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)sender {
    return (unit||active)?NSDragOperationNone:NSDragOperationCopy;
}
- (BOOL)performDragOperation:(id<NSDraggingInfo>)sender {
    NSURL *url=[NSURL URLFromPasteboard:sender.draggingPasteboard];
    if(unit||!url.isFileURL||active)return NO;
    [self loadStem:url];return YES;
}
- (void)open:(id)sender {
    if(active){active->cancel=true;return;}
    NSOpenPanel *panel=NSOpenPanel.openPanel;
    panel.allowedContentTypes=@[UTTypeAudio];panel.allowsMultipleSelection=NO;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result){
        if(result==NSModalResponseOK)[self loadStem:panel.URL];
    }];
}
- (void)loadStem:(NSURL*)url {
    if(active)return;
    [self work:url destination:nil];
}
- (void)save:(id)sender {
    NSSavePanel *panel=NSSavePanel.savePanel;
    panel.allowedContentTypes=@[UTTypeWAV];
    panel.nameFieldStringValue=[source.lastPathComponent.stringByDeletingPathExtension stringByAppendingString:@" - Stem Fix.wav"];
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result){
        if(result!=NSModalResponseOK)return;
        if([NSFileManager.defaultManager fileExistsAtPath:panel.URL.path]){
            self->status=@"Choose a new filename. Existing files are protected.";self.needsDisplay=YES;return;
        }
        [self work:self->source destination:panel.URL];
    }];
}
- (void)work:(NSURL*)url destination:(NSURL*)dest {
    if(active)return;
    NSDate *stamp=nil;[url getResourceValue:&stamp forKey:NSURLContentModificationDateKey error:nil];
    if(dest&&![stamp isEqualToDate:sourceDate]){status=@"Source changed • reopen the stem";self.needsDisplay=YES;return;}
    auto job=std::make_shared<sf::Job>();
    job->result=config;job->length=length;job->rate=rate;active=job;
    status=dest?@"Exporting WAV":@"Analysing drum stem";[self updateControls];
    __weak SFPane *weak=self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        @autoreleasepool {
            NSURL *temp=dest?[[dest URLByDeletingLastPathComponent] URLByAppendingPathComponent:
                [NSUUID.UUID.UUIDString stringByAppendingString:@".wav"]]:nil;
            bool ok=job->process(url,temp);
            if(dest) {
                NSError *err=nil;
                if(ok&&!job->cancel)ok=[NSFileManager.defaultManager moveItemAtURL:temp toURL:dest error:&err];
                else ok=false;
                if(!ok){[NSFileManager.defaultManager removeItemAtURL:temp error:nil];if(err)job->error=err.localizedDescription;}
            }
            dispatch_async(dispatch_get_main_queue(),^{
                SFPane *v=weak;if(!v)return;
                v->active.reset();
                if(!ok||(!dest&&job->cancel))v->status=job->error?:@"Cancelled";
                else if(dest)v->status=[@"Saved  •  " stringByAppendingString:dest.lastPathComponent];
                else {
                    v->config=job->result;v->source=url;v->sourceDate=stamp;
                    v->length=job->length;v->rate=job->rate;
                    v->config.mode&=sf::Options;v->mode.selectedSegment=0;v->matchButton.state=NSControlStateValueOff;
                    v->undoable=false;
                    v->selected=v->config.map.ref;v->first=v->selected;[v scroll:-3];
                    v->status=url.lastPathComponent;
                    [v publish];
                }
                [v updateControls];
            });
        }
    });
}
- (void)copyReport:(id)sender {
    auto& m=config.map;
    NSMutableString *s=[NSMutableString stringWithFormat:@"Stem Fix • Reference %@ • %.0f%% strength\nStart\tPeak dBFS\tRMS dBFS\tKick-like\tSnare-like\tSide dB\tCorrelation\tGain dB\t320 Hz dB\t3300 Hz dB\tSide trim dB\tMax tail trim dB\tKick band dB\tSnare band dB\tProtected\tReview\n",clockText(m.ref*8),100*config.amount];
    if(unit)[s insertString:[NSString stringWithFormat:@"Project start of captured pass: %.3f s. Times below are relative.\n",m.offset] atIndex:0];
    for(int i=0;i<m.count;i++){
        auto& z=m.stats[i];
        auto p=sf::plan(config,i);
        [s appendFormat:@"%@\t%.2f\t%.1f\t%d\t%d\t%.1f\t%.2f\t%+.2f\t%+.2f\t%+.2f\t%+.2f\t%+.2f\t%+.2f\t%+.2f\t%@\t%@\n",clockText(i*8),z.peakDB(),z.rms,z.kicks,z.snares,z.width,z.correlation,m.gain[i]*config.amount,p.box*config.amount,p.crack*config.amount,p.side*config.amount,p.tail*config.amount,p.kick*config.amount,p.snare*config.amount,config.keep[i]?@"Yes":@"No",notes(m,i)];
    }
    [NSPasteboard.generalPasteboard clearContents];
    [NSPasteboard.generalPasteboard setString:s forType:NSPasteboardTypeString];
    status=@"Report copied • paste into Notes or a spreadsheet";self.needsDisplay=YES;
}
- (void)drawRect:(NSRect)dirty {
    auto& m=config.map;
    box(0,0,860,624,0x101622);
    for(int i=0;i<5;i++){
        int h=6+int(21*std::abs(sin(i*1.1)));box(24+5*i,32-h*.5,3,h,mint,1);
    }
    label(@"Stem Fix",60,15,23,pale,true);
    label(unit?@"LOGIC  /  0.4.1":@"OFFLINE  /  WAV",176,24,11,mint,true);
    NSString *line=active?[NSString stringWithFormat:@"%@   %d%%",status,active->progress.load()]:status;
    [line drawInRect:NSMakeRect(24,52,804,19) withAttributes:@{NSFontAttributeName:[NSFont systemFontOfSize:13],NSForegroundColorAttributeName:color(muted)}];
    box(20,82,820,161,0x192333,9);
    if(unit && (tracking||!m.count)){
        label(tracking?(listening?@"Listening to this track":@"Waiting for playback"):@"Analyse this track",322,125,20,pale,true);
        label(tracking?@"Play one continuous pass. Stop in Logic or click Finish.":@"Click Analyse track, then press Play in Logic.",260,165,14);
    }else if(!m.count){
        label(@"Analyse a drum stem",320,128,20,pale,true);
        label(@"Drop audio here or choose Open stem to get started.",258,165,14);
    }
    if(!m.count||tracking){
        label(@"What the scan looks for",28,316,17,pale,true);
        label(@"01     Level drift",28,362,14,mint,true);
        label(@"Compare similar kick and snare attacks in eight-second sections.",210,362,14,pale);
        label(@"02     Tone changes",28,403,14,mint,true);
        label(@"Check bass tails, kick midrange and snare brightness by ear.",210,403,14,pale);
        label(@"03     Stereo image",28,444,14,mint,true);
        label(@"Find shifts in width and sections with negative correlation.",210,444,14,pale);
        label(@"Tail, Tone and Width are optional. Start with level repair and compare each switch on replay.",28,487,13);
    }else{
        double scale=800/m.seconds;
        int adjustments=0;
        for(int i=0;i<m.count;i++) {
            double x=30+i*8*scale, w=std::min(8.,m.seconds-i*8)*scale;
            auto move=sf::plan(config,i);
            if(config.amount&&(m.gain[i]||move.box||move.crack||move.side||move.tail||move.kick||move.snare))adjustments++;
            if(config.keep[i])box(x,91,w,127,0x423626);
            else if(i==m.ref)box(x,91,w,127,0x16483f);
            else if(i==selected)box(x,91,w,127,0x344962);
            auto d=sf::compare(m.stats[i],m.stats[m.ref]);
            if(m.stats[i].highPeak()||m.stats[i].monoRisk()||d.width||d.snare||d.kick||d.phase||d.decay)box(x,91,std::max(1.,w-1),3,amber);
        }
        float top=.00001;
        for(float p:m.peaks)top=std::max(top,p);
        for(int i=0;i<800;i++){
            int ix=int(i*sf::columns/800.);
            double h=std::max(1.,70.*sqrt(std::max(m.peaks[ix],m.peaks[ix+1])/top));
            box(30+i,136-h/2,1,h,0x7290ad);
        }
        box(30,194,800,1,0x3c5166);
        NSBezierPath *path=NSBezierPath.bezierPath;
        for(int i=0;i<=800;i++){
            NSPoint p=NSMakePoint(30+i,194-6*config.amount*m.correction(i/scale));
            if(!i)[path moveToPoint:p];else [path lineToPoint:p];
        }
        [color(mint) setStroke];path.lineWidth=2;[path stroke];
        if(unit&&position>=0&&position>=m.offset&&position<m.offset+m.seconds)
            box(30+(position-m.offset)*scale,90,1,127,0xffffff);
        label(@"00:00",30,220,11);label(@"Gain curve",188,220,11,mint,true);
        label(@"Review cue",301,220,11,amber,true);
        label([NSString stringWithFormat:@"%d of %d sections adjusted",adjustments,m.count],470,220,11);
        label(clockText(m.seconds),789,220,11);
        label([NSString stringWithFormat:@"Ref %@    •    Selected %@",clockText(m.ref*8),clockText(selected*8)],514,258,12,pale);
        auto p=sf::plan(config,selected);
        auto& current=m.stats[selected];
        NSMutableString *detail=[NSMutableString stringWithFormat:@"Peak %.1f dBFS    •    Correlation %+.2f",current.peakDB(),current.correlation];
        auto add=[&](NSString *name,double db){
            if(db&&config.amount)[detail appendFormat:@"    %@ %+.1f",name,db*config.amount];
        };
        if(config.keep[selected])[detail appendString:@"    •    Original preserved"];
        else{
            add(@"Gain",m.gain[selected]);add(@"K",p.kick);add(@"S",p.snare);
            add(@"320 Hz",p.box);add(@"3.3 kHz",p.crack);add(@"Side",p.side);add(@"Tail",p.tail);
        }
        label(detail,31,282,11,current.highPeak()||current.monoRisk()?amber:muted);
        label(@"START",31,298,11);label(@"RMS",102,298,11);label(@"HITS   K / S",180,298,11);
        label(@"GAIN",278,298,11);label(@"LISTEN FOR   /   ESTIMATES",364,298,11);
        for(int i=first;i<std::min(m.count,first+7);i++){
            int y=320+(i-first)*28;
            box(22,y,816,27,i==selected?0x2a4057:i==m.ref?0x183f3b:0x171f2d,3);
            auto z=m.stats[i];
            label(clockText(i*8),31,y+5,13,i==m.ref?mint:pale,true);
            label(z.rms<-90?@"—":[NSString stringWithFormat:@"%.1f",z.rms],102,y+5,13);
            label([NSString stringWithFormat:@"%d / %d",z.kicks,z.snares],180,y+5,13);
            label(m.gain[i]?[NSString stringWithFormat:@"%+.1f dB",m.gain[i]*config.amount]:@"—",278,y+5,13,m.gain[i]?mint:muted,true);
            auto move=sf::plan(config,i);
            NSString *action=[NSString stringWithFormat:@"%@%@%@%@%@",move.kick?@"K  ":@"",move.snare?@"S  ":@"",move.tail?@"Tail  ":@"",(move.box||move.crack)?@"EQ  ":@"",move.side?@"M/S":@""];
            label(config.keep[i]?@"Kept original":action,708,y+5,11,config.keep[i]?amber:mint,true);
            [notes(m,i) drawInRect:NSMakeRect(364,y+5,340,20) withAttributes:@{NSFontAttributeName:[NSFont systemFontOfSize:12],NSForegroundColorAttributeName:color(pale)}];
        }
    }
    box(20,528,820,1,0x303a49);
    label([NSString stringWithFormat:@"STRENGTH     %.0f%%",100*config.amount],26,542,12,mint,true);
    if(unit){
        NSString *path=tracking?@"ANALYSING   /   ORIGINAL":!m.count?@"AWAITING ANALYSIS":
            !config.amount?@"ORIGINAL   /   ZERO STRENGTH":
            (config.mode&1)?@"REPAIR SELECTED":@"ORIGINAL SELECTED";
        label(path,280,542,11,(config.mode&1)&&config.amount&&!tracking&&m.count?mint:amber,true);
        label(@"CAPTURE START",731,542,11);
        label(m.count?[NSString stringWithFormat:@"%.3f s",m.offset]:@"Automatic",731,567,12,mint);
        label(position<0?@"Waiting for host":[NSString stringWithFormat:@"Host  %@",clockText(position)],603,567,12,position<0?amber:muted);
    }else label(@"Click a section, then choose Use as reference. Only rows with enough hits qualify.",271,560,13,pale);
    NSString *tip=@"Export applies all enabled corrections to a new 32-bit float WAV.";
    if(unit){
        if(tracking||!m.count)tip=@"The first pass measures track input and leaves it unchanged.";
        else if(!config.amount)tip=@"Raise Strength to hear a correction.";
        else if(!(config.mode&1))tip=@"Original is selected. Switch to Repair to hear the proposed changes.";
        else if(config.mode&2)tip=@"Match level is for comparison. Turn it off before bouncing.";
        else tip=@"Repair selected. Replay the captured range or bounce in Logic.";
    }
    label(tip,270,598,12);
}
@end

#ifdef STANDALONE
@interface SFDelegate : NSObject <NSApplicationDelegate>
@property(strong) NSWindow *window;
@end
@implementation SFDelegate
- (void)applicationDidFinishLaunching:(NSNotification*)note {
    SFPane *pane=[[SFPane alloc] initWithUnit:nullptr];
    self.window=[[NSWindow alloc] initWithContentRect:pane.frame styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable backing:NSBackingStoreBuffered defer:NO];
    self.window.releasedWhenClosed=NO;self.window.contentView=pane;self.window.title=@"Stem Fix   /   0.4.1";
    [self.window center];[self.window makeKeyAndOrderFront:nil];[NSApp activate];
    if(NSProcessInfo.processInfo.arguments.count==2) {
        NSString *file=NSProcessInfo.processInfo.arguments.lastObject;
        if([file hasPrefix:@"/"])[pane loadStem:[NSURL fileURLWithPath:file]];
    }
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)app{return YES;}
@end
int main() { @autoreleasepool {
    NSApplication *app=NSApplication.sharedApplication;
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    SFDelegate *delegate=[SFDelegate new];app.delegate=delegate;
    NSMenu *bar=[NSMenu new];
    NSMenuItem *item=[bar addItemWithTitle:@"Stem Fix" action:nil keyEquivalent:@""];
    item.submenu=[NSMenu new];[item.submenu addItemWithTitle:@"Quit Stem Fix" action:@selector(terminate:) keyEquivalent:@"q"];
    app.mainMenu=bar;[app run]; (void)delegate;
} }
#else
@interface StemFixViewFactory : NSObject <AUCocoaUIBase> @end
@implementation StemFixViewFactory
- (unsigned)interfaceVersion{return 0;}
- (NSString*)description{return @"Stem Fix";}
- (NSView*)uiViewForAudioUnit:(AudioUnit)unit withSize:(NSSize)size {
    return [[SFPane alloc] initWithUnit:unit];
}
@end
#endif
