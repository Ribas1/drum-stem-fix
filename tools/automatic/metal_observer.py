"""Instrument proposals from new spectral energy. Times are integer ms."""
from collections import defaultdict
import numpy as np
from scipy.signal import find_peaks
from .cymbal_context import SHELL
from .recovery import validate


def bands(x):
    out=[]
    for start in range(0,len(x)-575,96000):
        a=x[start:start+96000+480]
        if len(a)<576:continue
        z=np.lib.stride_tricks.sliding_window_view(a,576,axis=0)[::96]
        f=np.fft.rfft(z*np.hanning(576),axis=-1)
        p=abs(np.stack([f.mean(1),(f[:,0]-f[:,1])*.5],1))**2
        out.append(np.add.reduceat(p,[4,12,24,36,49,63,79,98,120,146,176,207],axis=2)[:,:,:-1])
    return np.concatenate(out)


def signature(p,i):
    before=p[i-17:i-4].mean(0)
    # Discount energy present before the strike separately on each side.
    profile=np.stack([np.maximum(0,p[i+a:i+b].mean(0)-floor*before)
                      for a,b,floor in [(0,8,.95),(8,20,.85),(20,44,.68),(44,73,.5)]])
    amp=np.sqrt(profile)
    amp[:,:,0:3]*=.09
    amp[:,1]*=1.6
    return amp.ravel()


def calibrate(bank):
    signatures=[]
    keys=[]
    for n,layers in bank.items():
        for v,x in layers.items():
            p=bands(np.pad(x[:9600],((4800,0),(0,0))))
            data=signature(p,47)
            if np.linalg.norm(data)<1e-6:continue
            signatures.append(data)
            keys.append((n,v))
    if not keys:raise ValueError('Empty kit')
    norms=np.linalg.norm(signatures,axis=1)
    return np.asarray(keys),np.asarray(signatures)/norms[:,None],norms


def observe(x,rows,model,labels):
    validate(x,rows)
    keys,templates,norms=model
    p=bands(x)
    envelope=np.sqrt(p[:,0,3:]+3*p[:,1,3:])
    flux=np.maximum(0,envelope[4:]-envelope[:-4]).sum(1)
    indexes=find_peaks(flux,distance=22,prominence=np.percentile(flux,85)*.45)[0]+4
    idx={t//2 for t,n,v in rows if n not in SHELL}
    candidates=sorted(idx.union(i+3 for i in indexes if all(abs(i+3-j)>12 for j in idx)))
    groups=defaultdict(list)
    for t,n,v in rows:
        if n in SHELL:groups[n].append(t)
    ready=[]
    for j in candidates:
        i=int(j-3)
        if i<17 or i+73>=len(p):continue
        data=signature(p,i)
        # Regress out coincident shells before estimating the cymbal.
        for n,times in groups.items():
            if min(abs(t-2*j)for t in times)>18:continue
            which=np.flatnonzero(keys[:,0]==n)
            if not len(which):continue
            k=which[np.argmax(templates[which]@data)]
            data=np.maximum(0,data-templates[k]*(templates[k]@data))
        mag=np.linalg.norm(data)
        if mag<1e-7:continue
        high=p[:,1,3:]
        rise=10*np.log10((high[i:i+15].mean()+1e-9)/(high[i-17:i-4].mean()+1e-9))
        scores=templates@(data/mag)
        ranked={}
        for k in scores.argsort()[::-1]:
            n,v=map(int,keys[k])
            if n in SHELL or n not in labels:continue
            if labels[n] not in ranked:ranked[labels[n]]=k
            if len(ranked)==2:break
        if len(ranked)<2:continue
        best,runner=ranked.values()
        n,v=map(int,keys[best])
        ready.append(dict(ms=int(2*j),note=n,velocity=v,similarity=float(scores[best]),
                          margin=float(scores[best]-scores[runner]),rise=float(rise),
                          level=float(20*np.log10(mag/norms[best])),mapped=j in idx))
    return ready


def propose(x,rows,model,labels,pads=()):
    observations=observe(x,rows,model,labels)
    result=[list(r) for r in rows]
    changes=[]
    for h in observations:
        t=h['ms']
        if any(abs(u-t)<200 for u in pads):continue
        if h['rise']<5 or h['similarity']<.85 or h['margin']<.035:continue
        near=[i for i,(u,n,v) in enumerate(result) if n not in SHELL and abs(t-u)<48]
        if not near and not h['mapped']:
            result.append([t,h['note'],h['velocity']])
            changes.append(dict(action='add',**h))
        elif h['mapped'] and len(near)==1 and h['margin']>.065:
            a=result[near[0]]
            if labels.get(a[1])!=labels[h['note']] and abs(a[0]-t)<=2:
                changes.append(dict(action='revoice',previous=a[1],**h))
                a[1]=h['note']
    validate(x,result)
    return sorted(result),changes
