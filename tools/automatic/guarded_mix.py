"""Refine only the non-shell high band. Keep original event decisions."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft
from . import guardrails as qa, timbre as tm, kit_decomposition as kd
from .phrase_voice import _frames,_power
from .cymbal_context import SHELL
from .recovery import validate


def proposal(source,base,fixed,weight):
    """Bounded smooth M/S correction with unchanged complex phase."""
    z=_frames(base-fixed)
    goal,bins=_power(_frames(source))
    shell,_=_power(_frames(fixed))
    p,_=_power(z)
    target=np.maximum(goal-shell,.02*goal)
    confidence=target/(target+shell+1e-10)
    db=10*np.log10((target+1e-11)/(p+1e-11))
    curve=gaussian_filter1d(np.clip(db,-7,4)*confidence,4,axis=2)
    centers=(bins[1:]+bins[:-1])/2
    freq=np.arange(z.shape[1])
    idx=np.searchsorted(centers,freq).clip(1,len(centers)-1)
    alpha=np.clip((freq-centers[idx-1])/(centers[idx]-centers[idx-1]),0,1)
    smooth=curve[:,idx-1]*(1-alpha[:,None])+curve[:,idx]*alpha[:,None]
    # No mid-channel gain in the kick/snare fingerprint range.
    taper=np.clip((freq*48000/1024-6300)/1100,0,1)
    time=np.interp(np.arange(z.shape[-1])*256,np.arange(len(weight))*480,weight)
    delta=z*(10**(smooth*taper[:,None]*time/20)-1)
    return (istft(delta,48000,nperseg=1024,noverlap=768)[1].T@tm.MS*2)[:len(base)]


def refine(source,base,fixed,rows,pads=()):
    for track in (source,base,fixed):
        validate(track,rows)
        if track.shape!=source.shape:
            raise ValueError('Unaligned buses')
    y,m,h,counts=kd.learn(source,rows)
    evidence=kd.separate(y,m,h,rows)
    result=base.copy()
    power=np.zeros_like(m)
    for t,n,v in rows:
        i=t//10
        if n in h and n not in SHELL:
            z=power[i:i+len(h[n])]
            z+=h[n][:len(z)]*(v/100)
    ratio=power[:,8:].sum((1,2))/(m[:,8:].sum((1,2))+1e-9)
    weight=np.zeros(len(y))
    for e in evidence:
        i=e['ms']//10
        a=weight[i:i+55]
        support=np.clip(e['support']*5,0,1)
        # Ambiguous timing never triggers rescheduling or insertion.
        a[:]=np.maximum(a,(.32+.68*support)*np.exp(-np.arange(len(a))/38))
    weight=gaussian_filter1d(weight*np.minimum(1,ratio),2)
    for t in pads:
        weight[max(0,t//10-25):t//10+100]=0
    for t,n,v in rows:
        if n in SHELL and n not in (36,38):
            weight[max(0,t//10-5):t//10+24]=0
    log=[]
    regions=[]
    # Independent blocks, with fades and no shared attack/tail samples.
    metal=sorted({t for t,n,v in rows if n not in SHELL})
    for start in range(0,len(base)//48,1000):
        end=min(start+1000,len(base)//48)
        times=[t-start for t in metal if start-320<=t<end]
        if end-start<500 or not times:
            continue
        lo=max(0,start-320)
        hi=min(len(base)//48,end+320)
        ts=[t+start-lo for t in times if t+start+320<=hi]
        if not ts:
            continue
        sl=slice(lo*48,hi*48)
        src,b,f=source[sl],base[sl],fixed[sl]
        w=weight[lo//10:hi//10]
        if not len(w) or w.max()<.05:
            continue
        delta=proposal(src,b,f,w)
        ramp=np.interp(np.arange(len(b))/48+lo,[start,start+65,end-65,end],[0,1,1,0])
        delta*=ramp[:,None]
        ref=qa.measurements(src)
        target=tm.fingerprint(src,ts)
        def score(z):
            hits=tm.error(target,tm.fingerprint(z,ts))
            values=qa.measurements(z)
            residual=np.stack([abs(u-v) for u,v in zip(ref[2:4],values[2:4])])
            return np.array([np.mean(abs(u-v)) for u,v in zip(ref,values)]),hits,residual
        before,hits,old=score(b)
        # Learn a soft veto from local 800 ms windows at 100 ms hops.
        _,_,trial=score((b+delta).astype(base.dtype))
        change=trial-old
        mask=np.ones(len(change[0]))
        for i in range(0,len(mask)-79,10):
            if np.any(change[:,i:i+80].sum(1)>0):
                mask[i:i+80]=0
        delta*=np.interp(np.arange(len(delta))/480,np.arange(len(mask)),
                         gaussian_filter1d(mask,2))[:,None]
        best=0.
        row=dict(start=start,end=end,amount=0.,gain=0.)
        for amount in (1.,.55):
            test=(b+amount*delta).astype(base.dtype)
            if np.max(abs(test))>=.999:
                continue
            after,new,local=score(test)
            gain=float((hits-new).mean())
            # Prevent a good block mean hiding poorer dynamics in a short fill.
            sums=np.cumsum(local-old,axis=1)
            if np.any(sums[:,80::10]-sums[:,:-80:10]>.02):
                continue
            if (np.any(after[:4]>before[:4]+1e-7) or after[4]>before[4]+1e-5
                or np.max(new-hits)>1e-6 or gain<.02 or gain<=best):
                continue
            best=gain
            result[start*48:end*48]=test[(start-lo)*48:(end-lo)*48]
            row.update(amount=amount,gain=gain)
        if best:
            regions.append((start*48,end*48))
        log.append(row)
    qa.verify(base,result,rows,rows,regions)
    return result,log,evidence,counts
