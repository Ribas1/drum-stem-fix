"""Refine rendered articulation and sustain without changing the performance."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from .cymbal_context import SHELL
from .cymbal_reconcile import _shape
from .cymbal_decay import profile
from .guardrails import db, evaluate
from .recovery import validate


def _energy(p):
    return db(p[:,:,:2].mean(2).sum(1))


def _edge(x, fade):
    return np.clip(np.minimum(np.arange(len(x)),np.arange(len(x))[::-1])/fade,0,1)[:,None]


def _decay(a,b):
    # Contiguous support, measured in 10 ms frames. Stop at a new attack
    # or the noise floor, even when the kit has a longer ringing sample.
    if len(a)<60:
        return None
    s=gaussian_filter1d(a,2)
    floor=max(-78, np.median(s[4:18])-47)
    end=len(s)
    for i in range(25,len(s)):
        if s[i]<floor or s[i]-min(s[i-12:i])>6:
            end=i
            break
    deficit=gaussian_filter1d(a-b,3)
    start=next((i for i in range(27,end-12) if np.min(deficit[i:i+12])>5),None)
    if start is None or s[start]<floor+5:
        return None
    return max(16,start-10),end


def _layer(x,y,sample):
    # Estimate missing stereo band power and supply it with kit phase.
    from .timbre import MS
    def high(z):
        return sosfiltfilt(butter(4,3400,fs=48000,btype='highpass',output='sos'),z,axis=0)@MS
    def power(z):
        p=(z*z).reshape(-1,480,2).mean(1)
        return gaussian_filter1d(p,2,axis=0)
    z=high(sample)
    needed=np.maximum(0,power(high(x))-power(high(y)))
    gain=np.sqrt(needed/(power(z)+1e-12)).clip(0,6)
    grid=np.arange(len(z))/480-.5
    scale=np.column_stack([np.interp(grid,np.arange(len(g)),g) for g in gain.T])
    layer=((z*scale)@MS*2)*_edge(z,3840)
    # Correct local modulation of the kit tail after the slow decay fit.
    for _ in range(2):
        residual=_energy(profile(x))-_energy(profile(y+layer))
        correction=np.interp(grid,np.arange(len(residual)),np.clip(residual,-5,5))
        layer*=10**(.85*correction[:,None]/20)
    return layer


def _windows(rows,labels,size,pads):
    events=sorted(rows)
    for j,(t,n,v) in enumerate(events):
        if n in SHELL or any(-220<=t-u<=1500 for u in pads):
            continue
        if labels.get(n) not in ('crash','ride','China','open hat'):
            continue
        if any(m not in SHELL and abs(t-u)<=45 for u,m,_ in events[max(0,j-6):j+7] if (u,m)!=(t,n)):
            continue
        stop=next((u for u,_,_ in events[j+1:] if u>t+15),size)
        stop=min(stop,min((u-200 for u in pads if u>t),default=size),size)
        yield t,n,v,stop,any(m in SHELL and abs(t-u)<=20 for u,m,_ in events[max(0,j-5):j+6])


def refine(source,base,rows,kit,labels,pads=()):
    validate(source,rows)
    validate(base,rows)
    if base.shape!=source.shape or abs(base).max()>=1:
        raise ValueError('Unaligned or clipped render')
    out=base.copy()
    log=[]
    for t,n,v,stop,overlap in _windows(rows,labels,len(base)//48,pads):
        frames=(stop-t)//10
        if frames<14:
            continue
        i=t*48
        if frames>=60 and kit.get(n):
            bank=kit[n]
            sample=bank[min(bank,key=lambda z:abs(z-v))]
            if sample.ndim!=2 or sample.shape[1]!=2 or not np.isfinite(sample).all():
                raise ValueError('Invalid sample')
            length=min(frames,len(sample)//480)
            span=slice(i,i+length*480)
            a,b=[_energy(profile(y[span])) for y in (source,base)]
            bounds=_decay(a,b)
            if bounds:
                lo,hi=bounds
                left,right=i+480*lo,i+480*hi
                # Match the recording frame grid for gain interpolation.
                offset=i%480
                left-=offset
                right-=offset
                seg=slice(left,right)
                x,y=source[seg],base[seg]
                delta=_layer(x,y,sample[480*lo-offset:480*hi-offset])
                _accept(out,x,y,delta,left,log,'sustain',t,n)
        if not overlap:
            continue
        # A narrow, shell-coincident hit can have a bright centre and
        # very little stereo wash. Do not infer a different MIDI voice.
        s=slice(i,i+min(18,frames)*480)
        x,y=source[s],base[s]
        p,q=profile(x),profile(y)
        # Band-specific width catches shell masking even when aggregate
        # stereo power is similar in both takes.
        def widths(z):
            return db(z[:,:,2])-db(z[:,:,:2].mean(2))
        if np.mean(abs(widths(p)-widths(q)))<3:
            continue
        hp=butter(12,6500,fs=48000,btype='highpass',output='sos')
        delta=sosfiltfilt(hp,_shape(x,y)-y,axis=0)*_edge(y,480)
        _accept(out,x,y,delta,i,log,'attack',t,n)
    return out,log


def _accept(out,x,y,delta,start,log,kind,t,n):
    before=evaluate(x,y,[])
    result=dict(kind=kind,ms=t,note=n,start=start//48,end=(start+len(x))//48,amount=0.)
    for amount in (1.,.5,.25):
        z=(y+delta*amount).astype(y.dtype)
        if not np.isfinite(z).all() or abs(z).max()>=1:
            continue
        after=evaluate(x,z,[])
        if (after['bands']<before['bands']-.04 and after['level']<before['level']
                and after['width']<=before['width']+.02 and after['rise']<=before['rise']+.02):
            out[start:start+len(x)]=z
            result.update(amount=amount,band_gain=before['bands']-after['bands'])
            break
    log.append(result)
