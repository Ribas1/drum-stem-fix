"""Build a sibling AU using a local StemFix 0.5.1 source checkout."""
import plistlib, subprocess, sys
from pathlib import Path
src,dest=map(Path,sys.argv[1:3])
here=Path(__file__).resolve().parent
bundle=dest/'StemFixPrepared.component'
binary=bundle/'Contents/MacOS/StemFixPrepared'
binary.parent.mkdir(parents=True,exist_ok=True)
info=plistlib.loads((src/'Info.plist').read_bytes())
info.update(CFBundleExecutable=binary.name,CFBundleIdentifier='local.sessiondrummer.StemFixPrepared',
            CFBundleName='Stem Fix Prepared',CFBundleVersion='79',CFBundleShortVersionString='0.7.9')
info['AudioComponents'][0].update(name='Session Drummer: Stem Fix Prepared',subtype='SfPr',
    factoryFunction='SF79Factory',description='Audition prepared 48 kHz stereo drum takes',version=1801)
(bundle/'Contents/Info.plist').write_bytes(plistlib.dumps(info))
s=(src/'Component.mm').read_text()
def replace(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
s=s.replace('SFBundleAnchor','SF79Anchor').replace('StemFixFactory','SF79Factory').replace('StemFixViewFactory','SF79ViewFactory').replace("'StFx'","'SfPr'")
replace('    sf::TrackCapture track;', '    prepared::Player player;\n    sf::TrackCapture track;')
replace('case sf::commandID:return prop','case prepared::property:return prop(sizeof(CFDataRef),true);\n            case sf::commandID:return prop')
replace('case kAudioUnitProperty_SetRenderCallback:put','case prepared::property:put(CFDataRef(nullptr));break;\n            case kAudioUnitProperty_SetRenderCallback:put')
replace('if(size!=bytes||!data)return kAudio_ParamError;','''if(size!=bytes||!data)return kAudio_ParamError;
        if(id==prepared::property){
            CFDataRef blob=*static_cast<const CFDataRef*>(data);
            if(!blob || CFGetTypeID(blob)!=CFDataGetTypeID())return kAudio_ParamError;
            return u->player.load(CFDataGetBytePtr(blob),CFDataGetLength(blob))?OSStatus(noErr):OSStatus(kAudio_ParamError);
        }''')
a=s.index('        if(u->track.feed')
b=s.index('        return noErr;',s.index('        u->reading=-1;',a))
s=s[:a]+'''        if(valid && playing && !u->bypass && u->player.play(pos,u->rate,
               (float*)io->mBuffers[0].mData,(float*)io->mBuffers[1].mData,n) && flags)
            *flags &= ~kAudioUnitRenderAction_OutputIsSilence;
'''+s[b:]
unit=dest/'Prepared.mm'
unit.write_text('#include "Prepared.hpp"\n'+s)
cmd=['xcrun','clang++','-std=c++20','-fobjc-arc','-O3','-Wall','-Wextra','-Werror','-I',src,'-I',here,
     '-framework','Cocoa','-framework','AudioToolbox','-framework','AVFoundation']
subprocess.run(cmd+['-bundle',unit,here/'View.mm','-o',binary],check=True)
subprocess.run(['codesign','--force','--sign','-',bundle],check=True)
subprocess.run(['codesign','--verify','--strict',bundle],check=True)
