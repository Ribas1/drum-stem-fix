"""Offline stereo transcription audit. Evidence prompts never edit the draft."""
import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks
from .recovery import validate
from .repeated_cymbals import db
from .cymbal_layers import HATS, CRASH

FAMILY = {36:'kick',35:'kick',38:'snare',40:'snare',37:'snare',
          **dict.fromkeys((41,43,45,47,48,50),'tom'),
          **dict.fromkeys(HATS,'closed hat'), **dict.fromkeys((24,25,46),'open hat'),
          **dict.fromkeys(CRASH,'crash'), **dict.fromkeys((51,53,59,60),'ride')}
METALS = {'closed hat','open hat','crash','ride'}


def features(audio):
    """20 ms windows, 10 ms advance. Retain stereo and side power."""
    validate(audio,[])
    windows = np.lib.stride_tricks.sliding_window_view(audio,960,axis=0)[::480]
    result = []
    for i in range(0,len(windows),512):
        z = np.fft.rfft(windows[i:i+512]*np.hanning(960),axis=2)
        p = np.stack([(abs(z)**2).mean(1),abs((z[:,0]-z[:,1])*.5)**2],axis=1)
        result.append(np.add.reduceat(p,[1,3,6,12,22,44,74,110,155,220,300,360],
                                      axis=2)[:,:,:-1]/172800)
    return np.concatenate(result)


def _signature(x):
    p = np.stack([x[:4].mean(0),x[4:10].mean(0),x[10:18].mean(0)])
    # Compress power before fitting to prevent a simultaneous kick dominating.
    f = np.concatenate([p[:,0],p[:,1,4:]*2],axis=1)**.35
    return f.ravel()/max(np.linalg.norm(f),1e-10)


def calibrate(samples):
    """Supply isolated hits from the target kit as (note, stereo clip)."""
    labels,atoms,examples = [],[],[]
    for note,clip in samples:
        if note not in FAMILY:
            continue
        x = features(clip[:9600])
        if len(x)<18 or np.max(x)<1e-11:
            continue
        examples.append(x[:18])
        labels.append(FAMILY[note])
        atoms.append(_signature(x))
    if not METALS.issubset(labels):
        raise ValueError('Supply open and closed hats, ride and crash examples')
    # Compare against simultaneous shell + metal examples at several ratios.
    mixtures = []
    for k,x in zip(labels,examples):
        if k not in METALS:
            continue
        for shell,y in zip(labels,examples):
            if shell not in ('kick','snare','tom'):
                continue
            for ratio in (.25,1,4):
                mixtures.append((k,_signature(x+y*ratio)))
    return (np.array(labels),np.array(atoms).T,
            np.array([k for k,x in mixtures]),np.array([x for k,x in mixtures]))


def identify(power,t,model):
    """Fit multiple voices at one onset. Scores are contributions, not odds."""
    i = round(t/10)
    if i<9 or i+18>len(power):
        return {},1.
    floor = power[i-9:i-2].mean(0)
    part = np.maximum(0,power[i:i+18]-floor*.8)
    if part.max()<1e-11:
        return {},1.
    labels,atoms,_,_ = model
    coef,loss = nnls(atoms,_signature(part),maxiter=10*len(labels))
    return {str(k):float(coef[labels==k].sum()) for k in sorted(set(labels))},float(loss)


def articulation(power, t, model):
    scores,loss = identify(power,t,model)
    if not scores:
        return [],loss
    labels,atoms,combined,templates = model
    if len(templates) and max(scores.get(k,0) for k in ('kick','snare','tom'))>.3:
        i = round(t/10)
        obs = _signature(np.maximum(0,power[i:i+18]-power[i-9:i-2].mean(0)*.8))
        distances = np.linalg.norm(templates-obs,axis=1)
        best = distances.argmin()
        solo = min(np.linalg.norm(a-obs) for n,a in zip(labels,atoms.T) if n not in METALS)
        if distances[best]<min(.32,solo*.92):
            return [str(combined[best])],float(distances[best])
    rank = sorted(METALS,key=lambda k:(-scores[k],k))
    accepted = []
    for k in rank:
        if scores[k]<.20 or scores[k]<.38*scores[rank[0]]:
            continue
        if k.endswith('hat') and any(v.endswith('hat') for v in accepted):
            continue
        accepted.append(k)
    return accepted,loss


def _novelty(power):
    """Spectral rises relative to the preceding 60 ms."""
    levels = np.column_stack([power[:,0,0],power[:,0,1:3].sum(1),
                              power[:,0,3:6].sum(1),power[:,0,6:].sum(1),
                              power[:,1,6:].sum(1)])
    floor = np.maximum(1e-10,np.percentile(levels,95,axis=0)*.001)
    def mean(n):
        c = np.vstack([np.zeros((1,5)),levels.cumsum(axis=0)])
        return (c[n:]-c[:-n])/n
    before,after = mean(6)[:-3],mean(3)[6:]
    return db(after+floor)-db(before+floor),db(after+floor)-db(floor)


def audit(raw,clean,events,model=None,preserved=()):
    """Flag disagreements. No event deletion, relocation or automatic relabel."""
    if raw.shape!=clean.shape or raw.ndim!=3 or raw.shape[1:]!=(2,11):
        raise ValueError('Expected aligned spectral features')
    if len(raw)<30:
        return []
    events = sorted(events)
    prompts = []
    def add(t,kind,voice,score,**details):
        if not any(-80<=t-p<=1250 for p in preserved):
            prompts.append(dict(ms=int(t),kind=kind,voice=voice,
                                score=round(float(score),3),**details))
    (x,a),(y,b) = _novelty(raw),_novelty(clean)
    rise,strength = np.minimum(x,y),np.minimum(a,b)
    # A missing attack requires agreement. Either view can veto a deletion.
    audible = np.maximum(a,b)
    transient = np.maximum(x,y)
    # A tom has more low-mid energy than a snare attack. Require a second
    # band for shells to avoid relabeling kick harmonics as new toms.
    times = np.arange(len(rise))*10+70
    voices = [(t,FAMILY[n]) for t,n,_ in events if n in FAMILY]
    metal_times = sorted({t for t,k in voices if k in METALS})
    for name,col in [('kick',0),('tom',1),('snare',2),('metal',3)]:
        relevant = metal_times if name=='metal' else [t for t,k in voices if k==name]
        notes = np.asarray(sorted(set(relevant)),int)
        peaks = find_peaks(rise[:,col],distance=6,prominence=2,height=4)[0]
        for j in peaks:
            t = int(times[j])
            if strength[j,col]<21 or any(abs(t-p)<=30 for p in notes):
                continue
            if len(notes) and min(abs(t-notes))<=70:
                near = int(notes[np.argmin(abs(t-notes))])
                at = rise[np.abs(times-near)<=20,col]
                if len(at) and rise[j,col]>at.max()+3:
                    add(t,'timing',name,rise[j,col]-at.max(),draft_ms=near)
                continue
            if name in ('snare','tom'):
                if any(abs(t-p)<=40 for p,k in voices if k in ('kick','tom','snare')):
                    continue
                if (name=='tom') != (strength[j,1]>strength[j,2]+3):
                    continue
            if name=='metal' and (rise[j,4]<3 or (
                    any(abs(t-p)<40 for p,k in voices if k not in METALS)
                    and (strength[j,4]<25 or strength[j,3]<26))):
                continue
            if rise[j,col]>=7:
                add(t,'missing',name,rise[j,col])
        for t in notes:
            loc = np.abs(times-t)<=40
            if not loc.any() or np.max(audible[loc,col])>=(15 if name=='metal' else 24):
                continue
            if np.max(transient[loc,col])<1.6 and not np.any(abs(times[peaks]-t)<=75):
                add(t,'extra',name,24-np.max(audible[loc,col]))
    if model is not None:
        for t in metal_times:
            if any(0<j-t<180 for j in metal_times):
                continue
            draft = {k for j,k in voices if k in METALS and abs(t-j)<=20}
            left,err = articulation(raw,t,model)
            right,other = articulation(clean,t,model)
            if left and left==right and max(err,other)<.28 and not draft.intersection(left):
                add(t,'articulation','/'.join(sorted(draft)),1-max(err,other),suggested=left)
    return sorted(prompts,key=lambda r:r['ms'])


def shortlist(raw,clean,hits,model,excluded=(),limit=3):
    """Prioritize new decay-based proposals with independent class ambiguity."""
    if model is None or limit<1:
        return []
    choices = []
    for h in hits:
        if h['decision']!='add' or not h.get('split_decay'):
            continue
        t = h['ms']
        if any(start-1500<=t<=end+1500 for start,end in excluded):
            continue
        a,loss = articulation(raw,t,model)
        b,other = articulation(clean,t,model)
        if not a or a!=b or 'crash' in a or max(loss,other)>.32:
            continue
        choices.append(dict(ms=t,voice='crash',alternative=a,fit_error=max(loss,other)))
    result = []
    for item in sorted(choices,key=lambda r:r['fit_error']):
        if all(abs(item['ms']-x['ms'])>4000 for x in result):
            result.append(item)
        if len(result)==limit:
            break
    return result
