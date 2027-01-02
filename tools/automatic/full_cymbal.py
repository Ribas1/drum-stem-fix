"""Offline full-voice replacement using isolated kit and shell buses."""
import numpy as np
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from .cymbal_context import SHELL
from .timbre import MS
from .recovery import validate


def groups(old,rows,labels,pads=()):
    """Group changed voices up to the next distinct cymbal onset."""
    old,rows=sorted(map(tuple,old)),sorted(map(tuple,rows))
    if (sorted((t,v) for t,n,v in old)!=sorted((t,v) for t,n,v in rows)
            or [e for e in old if e[1] in SHELL]!=[e for e in rows if e[1] in SHELL]):
        raise ValueError('Timing, velocity or shell change')
    metal=[r for r in rows if r[1] not in SHELL]
    changed=set(rows)-set(old)
    current=[]
    for i,(t,n,v) in enumerate(metal):
        if (t,n,v) not in changed:
            continue
        if n not in labels:
            raise ValueError('Unknown kit note')
        current.append((t,n,v))
        nxt=metal[i+1] if i+1<len(metal) else None
        if nxt in changed and nxt[0]-t<1500:
            continue
        stop=min(t+4000,nxt[0] if nxt else t+4000)
        start=current[0][0]
        if (stop-t<150 or any(start-80<u<stop and (u,j,w) not in current for u,j,w in metal)
                or any(start<p+1500 and stop>p-220 for p in pads)):
            raise ValueError('Overlapping layer, pad or insufficient release')
        yield start,stop,current
        current=[]


def _frames(z):
    return stft((z@MS).T,48000,nperseg=960,noverlap=840)[2]


def _wave(z,size):
    return (istft(z,48000,nperseg=960,noverlap=840)[1].T@MS*2)[:size]


def _power(z):
    return gaussian_filter1d(gaussian_filter1d(abs(z)**2,2,axis=1),2,axis=2)


def _mix(x,shell,metal,parent):
    # All phase and transients come from the isolated instrument bounces.
    ref=_frames(x)
    s,c=map(_frames,(shell,metal))
    a,b,p=map(_power,(s,c,ref))
    hz=np.arange(len(c[0]))*50
    # Shell energy is concentrated at the fundamental and early transients.
    share=a/(a+b+1e-14)
    allocation=share*(1-np.interp(hz,[0,180,1200,6000],[0,.01,.05,.12])[None,:,None])
    locked=_power(_frames(parent))
    # Keep the drum envelope in the body and fundamental bands.
    weight=np.interp(hz,[0,450,1250,2800],[0,.03,.35,1])[None,:,None]
    p=(1-weight)*locked+weight*p
    gain=np.sqrt(p*allocation/(a+1e-14)).clip(.02,3)
    drum=s*gain
    wanted=np.maximum(p-_power(drum),p*(1-allocation)*.5)
    cym=c*np.sqrt(wanted/(b+1e-14)).clip(.005,4)
    for _ in range(3):
        ratio=np.sqrt((p+1e-14)/(_power(drum+cym)+1e-14)).clip(.35,2)
        drum*=ratio
        cym*=ratio
    from .iteration_review import levels
    drums=_wave(drum,len(x))
    metal=_wave(cym,len(x))
    hp=butter(6,3300,fs=48000,btype='highpass',output='sos')
    for _ in range(3):
        difference=levels(x)-levels(drums+metal)
        gain=np.interp(np.arange(len(x))/480-.5,np.arange(len(difference)),difference.clip(-6,6))
        adjustment=(10**(.86*gain/20)-1)[:,None]
        drums+=adjustment*sosfiltfilt(hp,drums,axis=0)
        metal+=adjustment*sosfiltfilt(hp,metal,axis=0)
    return drums,metal


def check_drums(before,after,rows,start,stop):
    """Check level and low-end waveform at every overlapping drum onset."""
    result=[]
    filt=butter(5,350,fs=48000,output='sos')
    for t,n,_ in rows:
        if n not in SHELL or not start-65<t<stop:
            continue
        a,b=[z[t*48:(t+65)*48] for z in (before,after)]
        if len(a)<480:
            raise ValueError('Truncated shell attack')
        db=lambda x,y:float(20*np.log10((np.std(y)+1e-10)/(np.std(x)+1e-10)))
        u,v=[sosfiltfilt(filt,z,axis=0).mean(1) for z in (a,b)]
        full=db(a,b)
        if max(np.std(u),np.std(v))<1e-5:
            raise ValueError('Cannot verify shell body')
        corr=float(np.corrcoef(u,v)[0,1])
        low=db(u,v)
        if not (abs(full)<=1.5 and abs(low)<=.75 and corr>=.95):
            raise ValueError('Shell protection failed')
        result.append(dict(ms=t,note=n,level_db=full,low_db=low,correlation=corr))
    return result


def render(source,parent,old,rows,labels,bounce,pads=(),*,capture=None):
    """bounce(start_ms,end_ms,notes) returns aligned drums and isolated replacement."""
    validate(source,old)
    validate(parent,old)
    validate(parent,rows)
    if source.shape!=parent.shape or abs(parent).max()>=1:
        raise ValueError('Bad parent')
    output=parent.copy()
    log=[]
    for start,stop,notes in groups(old,rows,labels,pads):
        stop=min(stop,len(source)//48)
        if stop-notes[-1][0]<150:
            raise ValueError('Truncated replacement')
        a=max(0,start//10*10-20)
        region=slice(a*48,stop*48)
        x=source[region]
        shell,metal=bounce(a,stop,notes)
        for bus in (shell,metal):
            validate(bus,[])
            if bus.shape!=x.shape or np.std(bus)<1e-7:
                raise ValueError('Missing or unaligned isolated bus')
        drums,cymbal=_mix(x,shell,metal,parent[region])
        time=np.arange(len(x))/48+a
        fade=np.interp(time,[a,start,stop-25,stop],[0,1,1,0])[:,None]
        if np.shares_memory(shell,parent) or np.shares_memory(metal,parent):
            raise ValueError('Expected independent bounces')
        output[region]=parent[region]*(1-fade)+fade*(drums+cymbal)
        checks=check_drums(parent,output,rows,a,stop)
        if capture is not None:
            capture(a,stop,drums,cymbal,fade)
        log.append(dict(start=start,stop=stop,notes=notes,drums=checks,
                        drum_rms=float(np.std(drums)),cymbal_rms=float(np.std(cymbal))))
    validate(output,rows)
    if abs(output).max()>=1:
        raise ValueError('Clipping')
    return output,log
