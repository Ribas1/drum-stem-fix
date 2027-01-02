"""Automatic phrase boundaries and source-supported cymbal continuation."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter,sosfiltfilt,stft,istft
from . import timbre as tm,guardrails as qa
from .cymbal_context import SHELL
from .cymbal_finish import _energy,_edge
from .cymbal_decay import profile
from .recovery import validate


def _texture(sample,size):
    """Overlap-add decorrelated grains from a ringing kit voice, never its attack."""
    hop=2400
    if len(sample)<hop*8:
        raise ValueError('Need a ringing sample')
    result=np.zeros((size+hop*3,2))
    window=np.sin(np.pi*(np.arange(2*hop)+.5)/(2*hop))[:,None]
    for j,start in enumerate(range(0,size+hop,hop)):
        offset=hop*3+int(((j*.61803398875)%1)*min(len(sample)-hop*5,36000))
        grain=sample[offset:offset+hop*2]
        result[start:start+2*hop]+=window*grain/max(1e-5,float(np.std(grain)))
    return result[hop:hop+size]


def _match(x,y):
    # Use only smoothed band powers from the source, preserving kit phase.
    def frames(z):
        return stft((z@tm.MS).T,48000,nperseg=480,noverlap=360)[2]
    edges=np.array([0,32,46,65,88,116,146,170,210,241])
    def power(f):
        return gaussian_filter1d(np.add.reduceat(abs(f)**2,edges[:-1],axis=1),2,axis=-1)
    f=frames(y)
    delta=10*np.log10((power(frames(x))+1e-14)/(power(f)+1e-14))
    gain=np.clip(delta,-65,30)
    gain[:,:1]=-90
    z=f*10**(np.repeat(gain,np.diff(edges),axis=1)/20)
    return (istft(z,48000,nperseg=480,noverlap=360)[1].T@tm.MS*2)[:len(y)]


def _fit(x,b,sample,weight,*,attack=False,offset=0):
    cut=6100 if attack else 5200
    strength=.66 if attack else .87
    hp=butter(12,cut,fs=48000,btype='highpass',output='sos')
    def high(z):
        return sosfiltfilt(hp,z,axis=0)
    layer=high(_match(x,sample))
    blend=weight[:,None]
    y=b+blend*(layer-high(b))
    for _ in range(2):
        y+=np.minimum(1,blend*3)*high(_match(x,y)-y)
    # Match the envelope of each attack after mixing the two signals.
    center=(np.arange(len(x))-offset)/480-.5
    for _ in range(1 if attack else 3):
        difference=_energy(profile(x[offset:]))-_energy(profile(y[offset:]))
        curve=np.interp(center,np.arange(len(difference)),difference.clip(-8,8))
        y+=high(y)*((10**(strength*curve/20)-1)*np.minimum(1,weight*4))[:,None]
    return high(y-b)*np.sin(_edge(x,480)*np.pi/2)**2


def _signature(x):
    db=tm.fingerprint(x,[0],windows=((15,60),(90,175)))[0]
    def features(p):
        return np.r_[(p-p.mean(1,keepdims=True)).flatten(),.65*(p[1]-p[0])]
    return np.r_[features(10*np.log10((10**(db/10)).sum(1))),.35*features(db[:,1])]


def _rank(x,group,kit):
    target=[_signature(x[t*48:(t+180)*48]) for t,n,v in group]
    scores={}
    for n,bank in kit.items():
        if not bank or n in SHELL:
            continue
        vals=[]
        for f,(_,_,v) in zip(target,group):
            sample=bank[min(bank,key=lambda z:abs(z-v))][:8640]
            if len(sample)<8640 or np.std(sample)<1e-5:
                break
            vals.append(float(np.mean(abs(f-_signature(sample)))))
        if len(vals)==len(group):
            scores[n]=np.array(vals)
    old=group[0][1]
    if old not in scores:
        return None
    best=min(scores,key=lambda n:scores[n].mean())
    margin=scores[old]-scores[best]
    if min(margin[::2].mean(),margin[1::2].mean())>.15 and margin.mean()>.35:
        return best
    return None


def _boundaries(x,metal,labels):
    # Detect a recurring quiet or narrow lead-in to a stable, louder voice.
    for i in range(len(metal)-7):
        run=metal[i:i+8]
        if len({n for t,n,v in run})!=1 or labels.get(run[0][1])!='crash':
            continue
        times=[t for t,n,v in run]
        steps=np.diff(times)
        if min(steps)<220 or max(steps)>1.35*min(steps) or (times[-1]+180)*48>len(x):
            continue
        if i and times[0]-metal[i-1][0]<180:
            continue
        power=[profile(x[t*48:(t+180)*48]) for t in times]
        side=np.array([np.median(qa.db(p[:,:,2].sum(1))) for p in power])
        if np.ptp(side[4:])>5 or max(side[:4])+3>min(side[4:]):
            continue
        if np.max(abs(side[:2]-side[2:4]))>5:
            continue
        yield run[:4]


def _gaps(a,b):
    # Use the source as an independent sustain detector. Never invent onsets.
    error=gaussian_filter1d(a-b,1)
    mask=(error>3)&(a>-72)
    for indices in np.split(np.flatnonzero(mask),np.flatnonzero(np.diff(np.flatnonzero(mask))>3)+1):
        if len(indices)<6 or max(error[indices])<7:
            continue
        l,r=int(indices[0]),int(indices[-1])+1
        if l<8 or np.ptp(gaussian_filter1d(a[l:r],2))>14:
            continue
        if np.median(a[l:r])>np.median(a[l-8:l])+5:
            continue
        yield l,r


def refine(source,base,rows,kit,labels,pads=()):
    validate(source,rows)
    validate(base,rows)
    if base.shape!=source.shape or abs(base).max()>=1:
        raise ValueError('Bad input audio')
    if any(n in SHELL or any(z.ndim!=2 or z.shape[1]!=2 or not np.isfinite(z).all()
                            for z in samples.values()) for n,samples in kit.items()):
        raise ValueError('Expected finite stereo cymbal samples only')
    result=base.copy()
    metal=sorted((t,n,v) for t,n,v in rows if n not in SHELL)
    updated=dict()
    log=[]
    def safe(l,r):
        return not any(l<p+1500 and r>p-220 for p in pads)
    def accept(l,r,delta):
        x=source[l:r]
        y=result[l:r]
        prev=qa.evaluate(x,y,[])
        for scale in (1.,.65,.35):
            z=(y+scale*delta).astype(y.dtype)
            if not np.isfinite(z).all() or abs(z).max()>=1:
                continue
            after=qa.evaluate(x,z,[])
            if (after['bands']<prev['bands']-.015 and after['level']<=prev['level']+.01
                 and after['rise']<=prev['rise']+.025 and after['width']<=prev['width']+.02):
                return z,scale
        return None,0.
    for group in _boundaries(source,metal,labels):
        if any(e in updated for e in group) or not safe(group[0][0],group[-1][0]+180):
            continue
        note=_rank(source,group,kit)
        if note is None:
            continue
        edits=[]
        for t,n,v in group:
            l,r=t*48,(t+180)*48
            sample=kit[note][min(kit[note],key=lambda z:abs(z-v))][:r-l]
            delta=_fit(source[l:r],base[l:r],sample,.4*_edge(sample,600)[:,0],attack=True,offset=(-l)%480)
            z,scale=accept(l,r,delta)
            log.append(dict(kind='voice',ms=t,old=n,note=note,amount=scale))
            edits.append((l,r,z))
        if all(z is not None for l,r,z in edits):
            for (l,r,z),event in zip(edits,group):
                result[l:r]=z
                updated[event]=note
        else:
            for h in log[-len(group):]:
                h['amount']=0.
    a,b=(_energy(profile(z)) for z in (source,base))
    for j,(t,n,v) in enumerate(metal):
        end=metal[j+1][0] if j+1<len(metal) else len(a)*10
        if not kit.get(n) or end-t<200 or (t,n,v) in updated:
            continue
        start=(t+9)//10
        for u,w in _gaps(a[start:end//10],b[start:end//10]):
            if any(lane in SHELL-{35,36,37,38,40} and (start+u)*10-100<=ms<(start+w)*10+60 for ms,lane,_ in rows):
                continue
            if u<14 or not safe(t,end) or (w-u<10 and np.median(a[start+u:start+w])<-55):
                continue
            l=(start+max(8,u-5))*480
            r=min(end//10,start+w+4)*480
            if r-l<4800 or l<0 or r>len(source):
                continue
            bank=kit[n]
            sample=bank[min(bank,key=lambda z:abs(z-v))]
            if len(sample)<19200 or np.std(sample[7200:14400])<1e-6:
                continue
            x,y=source[l:r],result[l:r]
            weight=np.interp(np.arange(len(x)),[0,1440,len(x)-720,len(x)-1],[0,1,1,0])
            delta=_fit(x,y,_texture(sample,len(x)),weight)
            z,scale=accept(l,r,delta)
            log.append(dict(kind='sustain',ms=l//48,end=r//48,note=n,amount=scale))
            if z is not None:
                result[l:r]=z
    final=sorted((t,updated.get((t,n,v),n),v)for t,n,v in rows)
    validate(result,final)
    if not np.isfinite(result).all() or abs(result).max()>=1:
        raise ValueError('Non-finite or clipped render')
    return result,final,log
