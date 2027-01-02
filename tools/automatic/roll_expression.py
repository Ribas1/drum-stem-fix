"""Measure tom voicing, accent and decay from stereo 48 kHz recordings."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .recovery import TOMS, validate


def signature(x, ms):
    """Subtract pre-hit power to discount ringing from earlier strokes."""
    def spectrum(start):
        z=x[start*48:(start+28)*48]
        return np.mean(abs(np.fft.rfft(z*np.hanning(len(z))[:,None],4800,axis=0))**2,axis=1)
    power=np.maximum(0,spectrum(ms)-spectrum(ms-31))
    tone=np.sqrt(power[9:34])
    tone/=max(np.linalg.norm(tone),1e-8)
    body,stick=[10*np.log10(1e-9+power[a:b].sum()) for a,b in [(10,34),(80,440)]]
    return tone,float(body),float(stick)


def infer(x,t,left,right):
    """Choose one of the local drums and follow the relative attack energy."""
    sig,body,stick=signature(x,t)
    refs=[signature(x,r[0]) for r in (left,right)]
    scores=[float(sig@s)-.008*min(20,abs((body-stick)-(b-h))) for s,b,h in refs]
    index=int(np.argmax(scores))
    voice=(left,right)[index][1]
    delta=np.median([.4*np.clip(body-b,-12,12)+.6*np.clip(stick-h,-12,12)
                     for _,b,h in refs])
    velocity=int(np.clip(round((left[2]+right[2])/2+2*delta),1,127))
    return voice,velocity,round(float(delta),3),round(max(scores),3)


def passages(x,rows,log,protected=()):
    """Combine recovered rolls and already mapped fast sequences."""
    validate(x,rows)
    spans=[tuple(item['anchors']) for item in log]
    times=sorted({int(t) for t,n,_ in rows if n in TOMS})
    for a,b,c in zip(times,times[1:],times[2:]):
        if 34<=min(b-a,c-b) and max(b-a,c-b)<=155 and abs(b-a-(c-b))<=.16*(c-a):
            spans.append((a,c))
    groups=[]
    for a,b in sorted(spans):
        if a<48 or (b+100)*48>len(x) or any(lo<=b+90 and hi>=a-10 for lo,hi in protected):
            continue
        if groups and groups[-1][1]>=a:
            groups[-1][1]=max(b,groups[-1][1])
        else:
            groups.append([a,b])
    return [[t for t in times if a<=t<=b] for a,b in groups]


def match(source,other,roll,groups):
    """Fit an isolated roll bus. No source waveform is mixed into the kit.

    Attack and body controls use alternate frames for estimating and checking
    gains. Test multiple strengths against the complete mix including bleed.
    """
    if any(z.shape!=source.shape or z.ndim!=2 or z.shape[1]!=2 or
           z.dtype.kind!='f' or not np.isfinite(z).all() for z in (source,other,roll)):
        raise ValueError('Expected aligned stereo float buses')
    result=roll.copy()
    report=[]
    previous=0
    bands=[butter(2,cut,btype='lowpass',fs=48000,output='sos') for cut in (380,4200)]
    def split(y):
        low,mid=[sosfiltfilt(f,y,axis=0) for f in bands]
        return np.array([low,mid-low,y-mid])
    def energy(y):
        return np.mean(y.reshape(3,-1,48,2)**2,axis=(2,3))
    for j,g in enumerate(groups):
        start=g[0]-8
        end=min(g[-1]+90,groups[j+1][0]-8 if j+1<len(groups) else len(source)//48)
        if start<previous or end*48>len(source) or end<=g[-1]+16 or any(b-a<24 for a,b in zip(g,g[1:])):
            raise ValueError('Invalid roll span')
        previous=end
        sl=slice(start*48,end*48)
        target=energy(split(source[sl]))
        fixed=split(other[sl])
        bus=split(roll[sl])
        bed=energy(fixed)
        power=energy(bus)
        grid=np.arange(end-start)
        knots=[0]; gains=[np.zeros(3)]
        for t,u in zip(g,g[1:]+[end]):
            for a,b in [(t,t+13),(t+13,min(t+54,u-4))]:
                ids=np.arange(a-start,b-start,2)
                if len(ids)<2:
                    continue
                want=target[:,ids].mean(1)
                have=(power[:,ids]+bed[:,ids]).mean(1)
                share=power[:,ids].mean(1)/(have+1e-12)
                delta=10*np.log10((want+1e-10)/(have+1e-10))
                knots.append((a+b)/2-start)
                gains.append(np.clip(delta,-6,5)*np.minimum(1,share*2))
        knots.append(end-start-1);gains.append(np.zeros(3))
        curve=np.array([np.interp(grid,knots,v) for v in np.array(gains).T])
        curve=np.array([np.interp(np.arange(len(roll[sl]))/48,grid,v) for v in curve])
        def error(y):
            actual=energy(split(other[sl]+y))
            diff=abs(10*np.log10((target+1e-9)/(actual+1e-9)))
            return float(diff[:,1::2].mean())
        before=best=error(roll[sl]); strength=0.
        for amount in (.5,1.):
            trial=np.sum(bus*10**(curve[:,:,None]*amount/20),axis=0)
            score=error(trial)
            if score<best and np.max(abs(other[sl]+trial))<1:
                result[sl]=trial
                best=score;strength=amount
        report.append(dict(times=g,before_db=before,after_db=best,strength=strength,
                           envelope_db=(np.array(gains)*strength).round(2).tolist()))
    return result,report
