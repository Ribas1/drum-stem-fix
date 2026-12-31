"""Kit-based evidence for overlapping drum hits. 48 kHz stereo float."""
import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks
from .voices import TOM
from .cymbal_context import SHELL
from .recovery import validate


def group(note,labels):
    if note in TOM:
        return 'tom-'+str(note)
    if note in SHELL:
        return 'kick' if note in (35,36) else 'snare'
    return labels.get(note,'unknown')


def features(x):
    """Use 80 ms pitched windows plus 20 ms stereo transients."""
    if x.shape!=(7680,2) or not np.isfinite(x).all():
        raise ValueError('Need 160 ms of aligned stereo')
    low = np.fft.rfft(x.reshape(2,3840,2)*np.hanning(3840)[None,:,None],7680,axis=1)
    pitch = abs(low[:,8:65]).mean(2)
    high = abs(np.fft.rfft(x.reshape(8,960,2)*np.hanning(960)[None,:,None],axis=1))
    metal = high[:,64:320].reshape(8,16,16,2).mean(2)
    return pitch,metal


def vector(post,pre):
    result = []
    for weight,x,bg in zip((1.,1.),post,pre):
        # Estimate the decaying bed without subtracting source waveforms.
        v = np.maximum(x-.8*bg[-1:],.04*x).ravel()
        result.append(weight*v/max(np.linalg.norm(v),1e-8))
    return np.concatenate(result)


def fit(bank,labels):
    ids,columns = [],[]
    for (n,v),(_,_,audio) in sorted(bank.items()):
        if len(audio)<7680 or np.std(audio[:7680])<1e-7:
            continue
        post = features(audio[:7680])
        ids.append(group(n,labels))
        columns.append(vector(post,[np.zeros_like(z) for z in post]))
    if not ids:
        raise ValueError('No usable samples')
    return ids,np.stack(columns,axis=1)


def inspect(model,clip):
    if clip.shape!=(15360,2):
        raise ValueError('Need 160 ms before and after the strike')
    ids,design = model
    pre,post = map(features,np.split(clip,2))
    target = vector(post,pre)
    # Crosstalk and sample variation make the fit evidence, not ground truth.
    if np.max(abs(clip[7680:]))<1e-6:
        return {},0.
    weights,error = nnls(design,target,maxiter=10*len(ids))
    evidence = {}
    for key,value in zip(ids,weights):
        evidence[key] = evidence.get(key,0.)+float(value)
    return evidence,float(error)


def scan(source,rows,labels,model,recognize=inspect):
    validate(source,rows)
    frames = source[:len(source)//480*480].reshape(-1,480,2)
    power = []
    for i in range(0,len(frames),1024):
        p = abs(np.fft.rfft(frames[i:i+1024]*np.hanning(480)[None,:,None],axis=1))**2
        power.extend(np.stack([p[:,1:5].mean((1,2)),p[:,32:160].mean((1,2))],axis=1))
    db = 10*np.log10(np.array(power)+1e-9)
    times = {t for t,_,_ in rows}
    extra = set()
    for col in db.T:
        rise = col[3:]-col[:-3]
        for j in find_peaks(rise,height=7,distance=7)[0]+3:
            if col[j]>np.percentile(col,75)-16 and all(abs(t-j*10)>45 for t in times|extra):
                extra.add(int(j*10))
    report = []
    for t in sorted(times|extra):
        i = t*48
        if i<7680 or i+7680>len(source):
            continue
        scores,err = recognize(model,source[i-7680:i+7680])
        mapped = sorted({group(n,labels) for u,n,v in rows if abs(u-t)<32})
        report.append(dict(ms=t,extra=t in extra,mapped=mapped,scores=scores,residual=err))
    return report


def reference_quality(bank):
    """Report low-frequency support per tom across the kit's velocity layers."""
    levels = {}
    for (n,v),(_,_,audio) in sorted(bank.items()):
        if n not in TOM or len(audio)<7680:
            continue
        x = audio[:7680]
        power = abs(np.fft.rfft(x*np.hanning(len(x))[:,None],axis=0))**2
        if power.sum()<1e-10:
            continue
        ratio = float(power[7:49].sum()/power.sum())
        levels.setdefault(n,[]).append(ratio)
    return {n:float(np.median(xs)) for n,xs in levels.items()}


def calibrated(bank,labels):
    """Keep distinct velocity layers and suppress unsupported tom references."""
    quality = reference_quality(bank)
    approved = {key:value for key,value in bank.items()
                if key[0] not in TOM or quality.get(key[0],0)>.2}
    return fit(approved,labels),quality


def ensemble(bank,labels):
    """Fit independent dynamics to avoid large banks crowding out rare voices."""
    quality = reference_quality(bank)
    approved = {key:value for key,value in bank.items()
                if key[0] not in TOM or quality.get(key[0],0)>.2}
    return [fit({k:b for k,b in approved.items() if k[1]==v},labels)
            for v in sorted({k[1] for k in approved})]


def pooled(models,clip):
    if not models:
        raise ValueError('Need a reference bank')
    results = [inspect(m,clip) for m in models]
    residuals = np.array([err for _,err in results])
    w = np.exp(-5*(residuals-residuals.min()))
    w /= w.sum()
    scores = {}
    for weight,(values,_) in zip(w,results):
        for key,v in values.items():
            scores[key] = scores.get(key,0.)+float(weight*v)
    return scores,float(w@residuals)
