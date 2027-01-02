"""Conservative source-only spectral and dynamic refinement, frame-aligned stereo."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft
from . import timbre as tm,guardrails as qa,listening_metrics as lm
from .phrase_voice import _frames,_power
from .cymbal_context import SHELL
from .verification import compare


def alternatives(x,b,f,context):
    """Reuse the same transform for three bounded hypotheses. No shell edits."""
    z=_frames(b-f)
    source,bins=_power(_frames(x))
    shell,_=_power(_frames(f))
    bed,_=_power(z)
    residual=np.maximum(source-shell,.02*source)
    share=bed/(shell+bed+1e-10)
    db=np.clip(10*np.log10((residual+1e-11)/(bed+1e-11)),-5,3)
    bands=(bins[1:]+bins[:-1])/2
    freq=np.arange(z.shape[1])
    idx=np.searchsorted(bands,freq).clip(1,len(bands)-1)
    w=np.clip((freq-bands[idx-1])/(bands[idx]-bands[idx-1]),0,1)[:,None]
    hp=np.clip((freq*48000/1024-6400)/1000,0,1)[:,None]
    colour=gaussian_filter1d(db,14,axis=2)
    envelope=gaussian_filter1d(db,3,axis=2)
    mean=envelope[:,4:,:].mean(1,keepdims=True)
    shapes={'tone':colour,'intensity':np.clip(mean,-2,2),'decay':envelope}
    if context=='isolated':
        shapes.pop('tone')
    elif context=='dense':
        shapes.pop('intensity')
    for name,value in shapes.items():
        gain=.70*value*share
        curve=(gain[:,idx-1]*(1-w)+gain[:,idx]*w)*hp
        delta=z*np.expm1(curve*np.log(10)/20)
        yield name,(istft(delta,48000,nperseg=1024,noverlap=768)[1].T@tm.MS*2)[:len(b)]


def adapt(source,base,fixed,rows,pads=()):
    for z in (source,base,fixed):
        qa.validate(z,rows)
        if z.shape!=source.shape:
            raise ValueError('Unaligned audio')
    y=base.copy()
    metal=sorted({t for t,n,v in rows if n not in SHELL})
    protected=list(pads)+[t for t,n,v in rows if n in SHELL and n not in (36,38)]
    size=len(y)//48
    log=[]
    regions=[]
    for a in range(0,size,2000):
        b=min(size,a+2000)
        hits=[t for t in metal if a<=t<b]
        if not hits or b-a<800 or any(a-400<=t<b+150 for t in protected):
            continue
        lo=max(0,a-400)
        hi=min(size,b+400)
        ts=[t-lo for t in metal if a-320<=t<b and t+320<=hi]
        if not ts:continue
        context='isolated' if len(hits)<=2 else 'dense' if np.median(np.diff(hits))<240 else 'repeated'
        sl=slice(lo*48,hi*48)
        x,m,f=source[sl],base[sl],fixed[sl]
        window=np.interp(np.arange(len(m))/48+lo,[a,a+85,b-85,b],[0,1,1,0])[:,None]
        ref=qa.measurements(x)
        fingerprint=tm.fingerprint(x,ts)
        old_features=qa.measurements(m)
        before=np.array([np.mean(abs(u-v)) for u,v in zip(ref,old_features)])
        old=tm.error(fingerprint,tm.fingerprint(m,ts))
        best=0.
        row=dict(start=a,end=b,context=context,choice='keep',gain=0.)
        scores=lm.compare(x,m)
        for tag,d in alternatives(x,m,f,context):
            candidate=(m+d*window).astype(m.dtype)
            if np.max(abs(candidate))>=.999:continue
            new_features=qa.measurements(candidate)
            after=np.array([np.mean(abs(u-v)) for u,v in zip(ref,new_features)])
            if np.any(after>before+1e-6):continue
            # Test local dynamics as well as overall colour. A cut at a
            # block boundary must not hide a weaker attack in either half.
            local=np.stack([abs(u-v)-abs(u-w) for u,v,w in
                            zip(ref[2:4],new_features[2:4],old_features[2:4])])
            j=(a-lo)//10
            if any(np.any(local[:,i:min(i+100,j+(b-a)//10)].sum(1)>1e-5)
                   for i in range(j,j+(b-a)//10,100)):
                continue
            new=tm.error(fingerprint,tm.fingerprint(candidate,ts))
            improvement=float(np.mean(old-new))
            if improvement<=max(.012,best) or np.any(new>old+1e-6):continue
            current=lm.compare(x,candidate)
            if any(current[k]>scores[k]+1e-6 for k in ('width','colour','brightness','decay')):continue
            y[a*48:b*48]=candidate[(a-lo)*48:(b-lo)*48]
            best=improvement
            row.update(choice=tag,gain=best)
        log.append(row)
        if best:regions.append((a*48,b*48))
    qa.verify(base,y,rows,rows,regions)
    return y,log


def run(x,base,fixed,rows,pads=(),checks=()):
    y,log=adapt(x,base,fixed,rows,pads)
    report=compare(x,base,y,rows,checks)
    passed=not any(h['worse'] for h in report)
    return (y if passed else base.copy()),dict(passed=passed,checks=report,blocks=log)
