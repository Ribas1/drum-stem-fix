"""M41. Supplemental offline evidence around mapped kicks and cymbals."""
import numpy as np
from scipy.optimize import nnls
from .instrument_audit import group, reference_quality
from .recovery import validate
from .voices import TOM

def _side(x):
    # Side energy exposes panned drums underneath a centered kick.
    y = x[:, 0] - x[:, 1]
    frames = np.lib.stride_tricks.sliding_window_view(y, 3456)[::384]
    return abs(np.fft.rfft(frames*np.hanning(3456), 4096)[:, 4:32])

def prepare(bank, labels):
    quality = reference_quality(bank)
    names, columns = [], []
    for (n, _), (_, _, x) in sorted(bank.items()):
        key = group(n, labels)
        if key not in ('kick','snare') and (n not in TOM or quality.get(n,0) <= .2):
            continue
        if len(x)<7680 or not np.isfinite(x[:7680]).all():
            raise ValueError('Need aligned reference audio')
        for ms in range(0, 49, 8):
            y = np.pad(x[:7680], ((3840+ms*48,0),(0,0)))[:11520]
            col = _side(y)[2:].ravel()
            norm = np.linalg.norm(col)
            if norm>1e-8:
                names.append((ms,key))
                columns.append(col/norm)
    if not columns:
        raise ValueError('Need shell references')
    return names, np.column_stack(columns)

def pitched(model, clip):
    names, matrix = model
    # A normalized fit is meaningless on nearly mono low frequencies.
    z = np.fft.rfft(clip[7680:12480]*np.hanning(4800)[:,None],axis=0)[4:32]
    if np.linalg.norm(z[:,0]-z[:,1]) <= .15*np.linalg.norm(z):
        return []
    z = _side(clip[3840:])
    y = np.maximum(0,z[2:] - np.median(z[:2],axis=0)).ravel()
    norm = np.linalg.norm(y)
    if norm<1e-7:
        return []
    weights, error = nnls(matrix, y/norm)
    result = []
    for name in sorted({k for _,k in names if k.startswith('tom-')}):
        values = [(t,w) for (t,k),w in zip(names,weights) if k==name and w>0]
        if values:
            peak = max(values,key=lambda p:p[1])[0]
            strength = sum(w for t,w in values if abs(t-peak)<=8)
            result.append((peak,name,float(strength*(1-error**2))))
    return sorted(result,key=lambda r:-r[2])[:1]

def _treble(clip):
    # Compare a fresh attack with the first strike and the intervening tail.
    frames = np.lib.stride_tricks.sliding_window_view(clip[7296:],576,axis=0)[::192]
    mag = abs(np.fft.rfft(frames*np.hanning(576),axis=-1)[:,:,36:228])
    z = mag.reshape(len(mag),2,12,16).mean(-1).reshape(len(mag),-1)
    return z

def tails(bank):
    curves = {}
    for (note, _), (_, _, x) in bank.items():
        if len(x)<7680:
            continue
        z = _treble(np.pad(x[:7680], ((7680,0),(0,0))))
        level = np.linalg.norm(z,axis=1)
        if level[2:9].mean()>1e-7:
            curves.setdefault(note,[]).append(level/level[2:9].mean())
    return {n:np.median(v,axis=0) for n,v in curves.items()}

def repeated(clip, key, curve):
    z = _treble(clip)
    level = np.linalg.norm(z,axis=1)
    expected = curve*level[2:9].mean()
    noise = _treble(np.pad(clip[:7680], ((7680,0),(0,0))))
    if level[2:9].mean() < 1.8*np.linalg.norm(noise[-15:],axis=1).mean():
        return []
    ref = z[2:8].mean(0)
    if np.linalg.norm(ref)<1e-7:
        return []
    hits = []
    for i in range(10,27):
        before = slice(i-6,i-1)
        after = slice(i,i+6)
        floor = max(expected[after].mean(),level[before].mean()*.7,1e-8)
        growth = level[after].mean()/floor
        rise = level[after].mean()/max(1e-8,level[before].mean())
        fresh = z[after].mean(0)-.7*z[before].mean(0)
        similarity = fresh@ref/max(1e-12,np.linalg.norm(fresh)*np.linalg.norm(ref))
        score = min(growth-1, rise-.9)*similarity**2
        if score>0 and similarity>.55 and rise>1.10:
            hits.append((4*i-8,key,float(score)))
    return sorted(hits,key=lambda r:-r[2])[:1]


def review(source, rows, labels, model, curves, proposals, protected=()):
    """Partition M40 hits and supplement them. Inclusive locks in ms.

    Returns strike, articulation and supplemental lists. Supplemental
    entries are a subset of strikes. Their scores are fit diagnostics,
    not probabilities and not comparable with M40 scores.
    """
    rows = list(rows)
    validate(source, rows)
    locks = list(protected)
    for a,b in locks:
        if not (isinstance(a,int) and isinstance(b,int) and 0<=a<=b):
            raise ValueError('Invalid lock')
    def locked(t):
        return any(a-16<=t<=b+16 for a,b in locks)

    events = [(t,group(n,labels),n) for t,n,_ in rows]
    hats = [t for t,k,_ in events if k.endswith('hat')]
    strikes, changes, extra = [], [], []
    for t,k,s in proposals:
        if locked(t):
            continue
        conflict = k.endswith('hat') and any(abs(t-u)<=16 for u in hats)
        (changes if conflict else strikes).append((t,k,s))

    for t,k,n in events:
        if t<160 or (t+160)*48>len(source) or locked(t):
            continue
        clip = source[(t-160)*48:(t+160)*48]
        if k=='kick':
            candidates = pitched(model,clip)
        elif (n in curves and k not in ('snare','unknown') and not k.startswith('tom-')
              and sum(t-24<=u<=t+124 for u,_,_ in events)==1):
            candidates = repeated(clip,k,curves[n])
        else:
            continue
        for offset,key,value in candidates:
            ms = t+offset
            if value<=.40 or locked(ms):
                continue
            if any(abs(u-ms)<=16 and (l==key or
                   (key.startswith('tom-') and l.startswith('tom-')))
                   for u,l,_ in events+strikes):
                continue
            hit = (ms,key,value)
            strikes.append(hit)
            extra.append(hit)
    return sorted(strikes),sorted(changes),sorted(extra)
