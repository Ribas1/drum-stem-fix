#import <Cocoa/Cocoa.h>
#import <AudioUnit/AUCocoaUIView.h>
#include "Prepared.hpp"
@interface SF79Pane : NSView
@property AudioUnit unit;
@property(strong) NSTextField* status;
@end
@implementation SF79Pane
- (void)openTake:(id)sender {
    NSOpenPanel* panel=[NSOpenPanel openPanel];
    panel.allowsMultipleSelection=NO;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result){
        if(result!=NSModalResponseOK)return;
        NSURL* url=panel.URL;
        NSNumber* size=nil;
        [url getResourceValue:&size forKey:NSURLFileSizeKey error:nil];
        if(!size || size.unsignedLongLongValue>460800016){
            self.status.stringValue=@"Invalid or oversized cache.";return;
        }
        NSData* d=[NSData dataWithContentsOfURL:url];
        CFDataRef blob=(__bridge CFDataRef)d;
        OSStatus err=AudioUnitSetProperty(self.unit,prepared::property,0,0,&blob,sizeof blob);
        self.status.stringValue=err?@"Could not load take. Previous state retained.":url.lastPathComponent;
    }];
}
@end
@interface SF79ViewFactory : NSObject <AUCocoaUIBase> @end
@implementation SF79ViewFactory
- (unsigned)interfaceVersion{return 0;}
- (NSString*)description{return @"Stem Fix • Prepared";}
- (NSView*)uiViewForAudioUnit:(AudioUnit)unit withSize:(NSSize)size {
    SF79Pane* pane=[[SF79Pane alloc]initWithFrame:NSMakeRect(0,0,480,135)];
    pane.unit=unit;
    pane.status=[NSTextField labelWithString:@"48 kHz stereo • Align the original drum stem at zero."];
    pane.status.frame=NSMakeRect(18,16,450,30);
    [pane addSubview:pane.status];
    NSButton* button=[NSButton buttonWithTitle:@"Open prepared take…" target:pane action:@selector(openTake:)];
    button.frame=NSMakeRect(18,64,225,38);
    [pane addSubview:button];
    return pane;
}
@end
