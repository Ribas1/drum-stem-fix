"""M44 supplemental repeat evidence learned from isolated passages."""
import numpy as np
from . import passage_review as pr, song_attacks as sa


def descriptors(power):
    """Measure changes over multiple time scales at 40–100 ms offsets."""
    p = np.asarray(power)
    if p.shape[-2:] != (38,16) or not np.isfinite(p).all() or np.min(p)<0:
        raise ValueError('Expected finite treble power traces')
    z = []
    ref = p[...,:6,:].mean(-2,keepdims=True)
    for width in (3,6,9):
        smooth = np.lib.stride_tricks.sliding_window_view(p,width,axis=-2).mean(-1)
        pre = smooth[...,9-width:25-width,:]
        post = smooth[...,9:25,:]
        diff = post-pre
        log = np.log((post+.01)/(pre+.01))
        corr = (diff*ref).sum(-1)/np.maximum(1e-8,np.linalg.norm(ref,axis=-1)*np.linalg.norm(diff,axis=-1))
        z.extend([log.mean(-1),log.std(-1),np.mean(log>0,axis=-1),
                  corr, np.log(.01+pre.mean(-1)),np.log(.01+post.mean(-1)),
                  np.mean(diff/(.05+ref),axis=-1)])
    return np.stack(z,axis=-1)


def learn(peers):
    """Train on unmodified decays and simulated second attacks in power space."""
    if len(peers)<8:
        return None
    p = np.stack(peers)
    rng = np.random.default_rng(44)
    anchors = np.arange(192)%len(p)
    rng.shuffle(anchors)
    donors = (anchors+rng.integers(1,len(p),len(anchors)))%len(p)
    negative = p[anchors].copy()
    wash = p[rng.integers(len(p),size=len(anchors))]
    negative += wash*rng.uniform(0,.35,(len(anchors),1,1))
    positive = negative.copy()
    offsets = rng.integers(10,26,len(anchors))
    for j,(i,t) in enumerate(zip(donors,offsets)):
        positive[j,t-1:] += p[i,:39-t]*rng.uniform(.07,.22)
    a = descriptors(negative)
    b = descriptors(positive)
    x = np.concatenate((a.reshape(-1,a.shape[-1]),b[np.arange(len(b)),offsets-10]))
    return sa.fit(x,np.arange(len(x))>=len(a)*16)


def predict(model, power):
    if model is None or power[:7].mean()<.1:
        return None
    score = model(descriptors(power))
    i = int(score.argmax())
    return 40+i*4,float(score[i])


def models(source,rows,labels,protected=()):
    data = sa.isolated(source, rows, labels, protected)
    curves = [pr.trace(source[(t-160)*48:(t+160)*48]) for t,*_ in data]
    for train,test in sa.folds(data):
        for key in sorted({data[i][1] for i in test}):
            peers = [curves[i] for i in train if data[i][1]==key]
            model = learn(peers)
            if model is not None:
                for i in test:
                    if data[i][1]==key:
                        yield data[i][0],key,model,curves[i]


def selected(result):
    # The first bin can catch the delayed peak of the original attack.
    return result is not None and result[0]>40 and result[1]>.965


def supplement(source, rows, labels, protected=(), prior=()):
    """Return additional hypotheses, suppressing earlier same-family proposals.

    Supply prior as (absolute ms, family) pairs. The model score is only
    a ranking signal. Each proposed layer still needs isolated evaluation.
    """
    occupied = list(prior)
    extra = []
    for t,key,model,power in models(source,rows,labels,protected):
        r = predict(model,power)
        if selected(r):
            ms = t+r[0]
            if not any(k==key and abs(ms-u)<=16 for u,k in occupied):
                extra.append((ms,key,r[1]))
                occupied.append((ms,key))
    return sorted(extra)
