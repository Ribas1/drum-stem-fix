"""M42. Song-specific offline evidence, never automatic note insertion."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .instrument_audit import group
from .recovery import validate


def features(clip):
    """Return centered pitch and treble attack descriptors at a kick."""
    if clip.shape != (15360, 2) or not np.isfinite(clip).all():
        raise ValueError('Expected finite stereo, 160 ms on each side')
    mono = clip.mean(1)
    offsets = (-4800, -480, 960, 2400)
    frames = np.stack([mono[7680+i:12480+i] for i in offsets])
    pitch = abs(np.fft.rfft(frames*np.hanning(4800), axis=1)[:, 4:35])
    scale = max(np.linalg.norm(pitch[1:]), 1e-8)
    fresh = np.maximum(0, pitch[1:]-pitch[:1]*.6)/scale
    low = np.log1p(40*fresh.mean(0))
    frames = clip.reshape(16, 960, 2)
    high = abs(np.fft.rfft(frames*np.hanning(960)[None,:,None], axis=1))
    bands = high[:,64:320].reshape(16,8,32,2).mean((2,3))
    bg = np.median(bands[3:7], axis=0)
    attack = bands[8:13]
    rise = np.log((attack+1e-7)/(bg+1e-7))
    metal = np.r_[np.log1p(500*attack/scale).ravel(), np.clip(rise,-3,3).ravel()]
    return low, metal


def fit(x, y):
    """Regularized logistic contrast using only this fold's training audio."""
    y = np.asarray(y, float)
    if min(y.sum(), len(y)-y.sum()) < 4:
        return None
    mean = x.mean(0)
    std = np.maximum(x.std(0), .001)
    z = np.clip((x-mean)/std, -4, 4)
    z = np.column_stack((z/np.sqrt(z.shape[1]), np.ones(len(z))))
    weight = np.where(y, .5/y.sum(), .5/(len(y)-y.sum()))
    def objective(w):
        a = z@w
        loss = weight@(np.logaddexp(0,a)-y*a) + .005*(w[:-1]@w[:-1])
        grad = z.T@(weight*(expit(a)-y))
        grad[:-1] += .01*w[:-1]
        return loss, grad
    result = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        return None
    w = result.x
    def predict(values):
        a = np.clip((values-mean)/std,-4,4)/np.sqrt(len(mean))
        return expit(a@w[:-1]+w[-1])
    return predict


def examples(source, rows, labels, protected=()):
    rows = list(rows)
    validate(source, rows)
    locks = list(protected)
    for a,b in locks:
        if not (isinstance(a,int) and isinstance(b,int) and 0<=a<=b):
            raise ValueError('Invalid lock')
    events = [(t,group(n,labels),v) for t,n,v in rows]
    data = []
    for t in sorted({i for i,k,_ in events if k=='kick'}):
        if t<160 or (t+160)*48>len(source) or any(t+160>=a and t-160<=b for a,b in locks):
            continue
        near = [(u,k,v) for u,k,v in events if abs(u-t)<=16]
        if any(k=='snare' for _,k,_ in near):
            continue
        tom = any(k.startswith('tom-') for _,k,_ in near)
        metal = [v for _,k,v in near if k not in ('kick','unknown') and not k.startswith('tom-')]
        clip = source[(t-160)*48:(t+160)*48]
        if np.max(abs(clip))>1e-6:
            data.append((t, tom, max(metal,default=0), *features(clip)))
    return data


def folds(data):
    """Hold out entire ten-second blocks and exclude adjacent context."""
    times = np.array([r[0] for r in data])
    blocks = times//10000
    for fold in range(5):
        test = np.flatnonzero(blocks%5==fold)
        phase = (times-10000*fold)%50000
        train = np.flatnonzero((phase>=11000)&(phase<49000))
        if len(test) and len(train):
            yield train,test


def scores(data):
    """Ratios for toms, logistic scores for cymbals. Neither is confidence."""
    from scipy.spatial.distance import cdist
    result = {}
    for train,test in folds(data):
        low = np.stack([r[3] for r in data])
        tom = np.array([data[i][1] for i in train], dtype=bool)
        if tom.sum()>=2 and (~tom).sum()>=6:
            dist = cdist(low[test],low[train])
            normal = np.sort(dist[:,~tom],axis=1)[:,:3].mean(1)
            ratio = normal/np.maximum(dist[:,tom].min(1),1e-6)
            for i,s in zip(test,ratio):
                result[data[i][0],'tom'] = float(s)
        # A rare low-frequency shape can be a new tom or a different
        # kick. Keep this evidence separate from positive tom matches.
        if (~tom).sum()>=24:
            normals = low[train][~tom]
            self_dist = np.sort(cdist(normals,normals),axis=1)[:,1:4].mean(1)
            scale = np.percentile(self_dist,95)
            if scale>1e-6:
                dist = np.sort(cdist(low[test],normals),axis=1)[:,:3].mean(1)
                for i,s in zip(test,dist/scale):
                    result[data[i][0],'unusual kick'] = float(s)
        high = np.stack([r[4] for r in data])
        model = fit(high[train], [bool(data[i][2]) for i in train])
        if model is not None:
            for i,s in zip(test,model(high[test])):
                result[data[i][0],'cymbal'] = float(s)
    return result


def review(source, rows, labels, protected=()):
    """Flag unmapped families at kick anchors. No pitch or velocity inferred."""
    rows, protected = list(rows), list(protected)
    data = examples(source, rows, labels, protected)
    transfer = centered(source, rows, labels, protected)
    evidence = scores(data)
    hits = []
    for t,tom,metal,_,_ in data:
        for key,present,threshold in [('tom',tom,1.), ('cymbal',metal,.65)]:
            s = evidence.get((t,key),0.)
            if not present and s>threshold:
                hits.append((t,key,s))
        unusual = evidence.get((t,'unusual kick'),0.)
        if not tom and evidence.get((t,'tom'),0.)<=1:
            if transfer.get(t,0.)>1.1:
                hits.append((t,'centered tom',transfer[t]))
            elif unusual>1.6:
                hits.append((t,'unusual kick',unusual))
    return hits


def envelope(clip):
    """Four millisecond hop, pooled treble power, relative to attack."""
    frames = np.lib.stride_tricks.sliding_window_view(clip[7680:],576,axis=0)[::192]
    mag = abs(np.fft.rfft(frames*np.hanning(576),axis=-1)[:,:,48:192])
    power = (mag**2).mean((1,2))
    return power/max(1e-10,power[:7].mean())


def isolated(source, rows, labels, protected=()):
    rows = list(rows)
    validate(source, rows)
    locks = list(protected)
    for a,b in locks:
        if not (isinstance(a,int) and isinstance(b,int) and 0<=a<=b):
            raise ValueError('Invalid lock')
    data = []
    for t,n,_ in rows:
        key = group(n,labels)
        if key in ('unknown','kick','snare') or key.startswith('tom-'):
            continue
        if t<160 or (t+160)*48>len(source) or any(t+160>=a and t-160<=b for a,b in locks):
            continue
        if sum(t-80<=u<=t+155 for u,_,_ in rows)!=1:
            continue
        data.append((t,key,n,envelope(source[(t-160)*48:(t+160)*48])))
    return data


def repeat_score(curves, power):
    """Look for a second rise relative to typical same-family decay."""
    if len(curves)<8:
        return None
    def contrast(x):
        level = np.log(.015+np.asarray(x))
        smooth = np.lib.stride_tricks.sliding_window_view(level,5,axis=-1).mean(-1)
        return smooth[...,9:26]-smooth[...,3:20]
    training = contrast(curves)
    median = np.median(training,axis=0)
    spread = np.maximum(.25,1.4826*np.median(abs(training-median),axis=0))
    growth = contrast(power)
    score = np.minimum((growth-median)/spread,growth/.16)
    i = int(score.argmax())
    return 4*(i+10),float(score[i])


def repeats(data, threshold=3.5):
    hits = []
    for train,test in folds(data):
        for i in test:
            t,key,_,power = data[i]
            curves = [data[j][3] for j in train if data[j][1]==key]
            result = repeat_score(curves,power)
            if result and result[1]>threshold:
                hits.append((t+result[0],key,result[1]))
    return sorted(hits)


def centered(source, rows, labels, protected=(), exclude=()):
    """Learn additional tom shapes from this recording's non-kick passages.

    Return ratios only. Exclude donor times in paired validation. All
    mixtures exist only in memory and never enter playback.
    """
    from scipy.signal import butter, sosfilt
    from scipy.spatial.distance import cdist
    rows, locks = list(rows), list(protected)
    data = examples(source, rows, labels, locks)
    blocked = set(exclude)
    donors = []
    filt = butter(3,400,fs=48000,output='sos')
    for t,n,_ in rows:
        if not group(n,labels).startswith('tom-') or t in blocked:
            continue
        if t<160 or (t+160)*48>len(source) or any(t+160>=a and t-160<=b for a,b in locks):
            continue
        if any(abs(u-t)<85 and group(m,labels) in ('kick','snare') for u,m,_ in rows):
            continue
        wave = sosfilt(filt,source[t*48:(t+160)*48].mean(1))
        if wave.std()>1e-6:
            donors.append((t,wave/wave.std()))
    result = {}
    for train,test in folds(data):
        normal = [i for i in train if not data[i][1]]
        if len(normal)<12:
            continue
        block = data[test[0]][0]//10000*10000
        templates = []
        for u,wave in donors:
            if not 11000<=(u-block)%50000<49000:
                continue
            for i in normal[::max(1,len(normal)//15)]:
                t = data[i][0]
                clip = source[(t-160)*48:(t+160)*48].copy()
                clip[7680:] += wave[:,None]*clip[7680:].std()*10**(-8/20)
                templates.append(features(clip)[0])
        if not templates:
            continue
        x = np.stack([data[i][3] for i in test])
        ordinary = np.stack([data[i][3] for i in normal])
        dist = np.sort(cdist(x,ordinary),axis=1)[:,:3].mean(1)
        ratio = dist/np.maximum(cdist(x,np.stack(templates)).min(1),1e-6)
        for i,s in zip(test,ratio):
            result[data[i][0]] = float(s)
    return result
