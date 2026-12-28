"""Diagnostic only. Score two metal labels at a single detected onset.

Fit on labeled recordings from other performances. Never pass the resulting
scores directly to the renderer. These outputs are not calibrated probabilities.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .recovery import validate

HATS = frozenset((21,24,25,42,44,46))
METAL = HATS.union((49,51,52,53,55,57,59,60))


def describe(source,t):
    """Stereo band balance and envelope in a 220 ms window around an onset."""
    if t<40 or (t+180)*48>len(source):
        raise ValueError('Incomplete window')
    chunk = source[(t-40)*48:(t+180)*48].reshape(11,960,2)
    z = np.fft.rfft(chunk*np.hanning(960)[None,:,None],axis=1)
    ix = [50,75,105,145,185,235,295,360]

    def band(y):
        return np.add.reduceat(abs(y)**2,ix,axis=1)[:,:-1]

    left,right = band(z[:,:,0]),band(z[:,:,1])
    mid = band((z[:,:,0]+z[:,:,1])*.5)
    side = band((z[:,:,0]-z[:,:,1])*.5)

    def db(a):
        return 10*np.log10(1e-10+a)

    def parts(l,r):
        def avg(a):
            return db(np.mean(a[l:r],0))
        level = avg(mid+side)
        width = avg(side)-avg(mid)
        pan = avg(left)-avg(right)
        return np.r_[level-level.mean(),width,pan]

    frames = db((mid+side).mean(1))
    signature = np.r_[parts(2,4),parts(4,7),parts(7,11),frames-np.mean(frames[2:4])]
    return np.clip(signature,-28,28)


def groups(rows):
    """Return (ms, crash 49 present, hat present) with a 15 ms tolerance."""
    result = []
    for t,n,_ in sorted(rows):
        if n not in METAL:
            continue
        if not result or t-result[-1][0]>15:
            result.append([t,False,False])
        result[-1][1] |= n==49
        result[-1][2] |= n in HATS
    return [tuple(row) for row in result]


def examples(source,events):
    rows = list(events)
    validate(source,rows)
    usable = [(t,a,b) for t,a,b in groups(rows) if t>=40 and (t+180)*48<=len(source)]
    x = np.asarray([describe(source,t) for t,a,b in usable]).reshape(-1,74)
    y = np.asarray([(a,b) for t,a,b in usable],dtype=float).reshape(-1,2)
    return x,y


def fit(x,y):
    """Fit separate regularized logistic models for crash 49 and any hat."""
    x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=74 or y.shape!=(len(x),2) or not len(x)
            or not np.isfinite(x).all() or not np.isin(y,[0,1]).all()
            or np.any(np.ptp(y,axis=0)==0)):
        raise ValueError('Need finite training examples and both classes for each label')
    mu,sd = x.mean(0),x.std(0)+.1

    def design(samples):
        return np.column_stack(((samples-mu)/sd,np.ones(len(samples))))

    matrix = design(x)

    def binary(label):
        def loss(w):
            z = matrix@w
            objective = np.logaddexp(0,z).sum()-label@z+np.dot(w[:-1],w[:-1])
            gradient = matrix.T@(expit(z)-label)+2*np.r_[w[:-1],0]
            return objective,gradient
        result = minimize(loss,np.zeros(matrix.shape[1]),method='L-BFGS-B',jac=True)
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    weights = np.column_stack((binary(y[:,0]),binary(y[:,1])))

    def predict(samples):
        samples = np.asarray(samples,dtype=float)
        if samples.ndim!=2 or samples.shape[1]!=74 or not np.isfinite(samples).all():
            raise ValueError('Expected finite signatures')
        return expit(design(samples)@weights)
    return predict


def probe(source,draft,model):
    """Use draft times, never the labeled reference times, for prediction."""
    rows = list(draft)
    validate(source,rows)
    times = [t for t,_,_ in groups(rows) if t>=40 and (t+180)*48<=len(source)]
    if not times:
        return []
    scores = model(np.asarray([describe(source,t) for t in times]))
    if (scores.shape!=(len(times),2) or not np.isfinite(scores).all()
            or np.any((scores<0)|(scores>1))):
        raise ValueError('Invalid model scores')
    return [(t,float(a),float(b)) for t,(a,b) in zip(times,scores)]


def counts(reference,predicted,tolerance=30):
    """Maximum one-to-one count under a fixed time tolerance, in ms."""
    if tolerance<0:
        raise ValueError('Negative tolerance')
    a,b = sorted(reference),sorted(predicted)
    i = j = matched = 0
    while i<len(a) and j<len(b):
        if b[j]<a[i]-tolerance:
            j += 1
        elif a[i]<b[j]-tolerance:
            i += 1
        else:
            matched += 1
            i += 1
            j += 1
    return dict(reference=len(a),predicted=len(b),matched=matched)


def evaluate(reference,predictions,threshold=.8):
    """Separate any metal onset, crash detection and simultaneous labels."""
    if not 0<threshold<=1:
        raise ValueError('Invalid threshold')
    ref = groups(reference)
    pred = list(predictions)
    return dict(
        metal=counts([t for t,_,_ in ref],[t for t,_,_ in pred]),
        crash=counts([t for t,a,_ in ref if a],[t for t,a,_ in pred if a>=threshold]),
        pair=counts([t for t,a,b in ref if a and b],
                    [t for t,a,b in pred if min(a,b)>=threshold]))
