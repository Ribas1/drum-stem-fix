"""Conservative shared-transient evidence for aligned 48 kHz stereo stems."""
import numpy as np
from scipy.signal import find_peaks


def cosine(x, y):
    return float(np.sum(x*y)/max(1e-14, np.linalg.norm(x)*np.linalg.norm(y)))


def level(x):
    return float(10*np.log10(1e-15+np.mean(x*x)))


def envelope(x):
    return np.sqrt(np.mean(x.reshape(-1, 96)**2, axis=1))


def features(x, y):
    """Measure a stereo window in whole milliseconds, without time realignment."""
    a, b = envelope(x), envelope(y)
    def spectrum(z):
        return np.abs(np.fft.rfft(z, axis=0))
    return dict(wave=cosine(x,y), envelope=cosine(a,b),
                spectrum=cosine(spectrum(x),spectrum(y)),
                lag=int(np.argmax(b))-int(np.argmax(a)))


def shared(f):
    return (abs(f['lag']) <= 2 and f['wave'] >= .75
            and f['envelope'] >= .9 and f['spectrum'] >= .8)


def attacks(drums):
    """Candidate peaks in ms, independent of the kit transcript."""
    env = envelope(drums[:len(drums)//48*48])
    return find_peaks(20*np.log10(env+1e-10), distance=75, height=-55,
                      prominence=10, wlen=121)[0]


def scan(drums, other, times, shift=0):
    """Positive evidence only. A negative result does not rule out bleed."""
    if (drums.shape != other.shape or drums.ndim != 2 or drums.shape[1] != 2
            or any(z.dtype.kind != 'f' or not np.isfinite(z).all() for z in (drums,other))):
        raise ValueError('Aligned, finite floating point stereo required')
    hits = []
    for t in map(int, times):
        if min(t,t+shift)<30 or (max(t,t+shift)+70)*48>len(drums):
            continue
        x = drums[(t-30)*48:(t+70)*48]
        y = other[(t+shift-30)*48:(t+shift+70)*48]
        if min(level(x),level(y)) < -62:
            continue
        f = features(x,y)
        if shared(f):
            hits.append(dict(ms=t, **f))
    return hits


def isolated_gaps(drums, hits, preserved, events):
    """Review candidates only. Never copy the auxiliary signal into the kit."""
    if len(preserved)<3:
        return []
    occupied = list(preserved)+[t for t,_,_ in events]
    gaps = []
    for hit in sorted(hits,key=lambda h:h['ms']):
        t = hit['ms']
        if (not shared(hit) or min(abs(t-u) for u in occupied)<500
                or not min(preserved)<t<max(preserved)
                or t<180 or (t+180)*48>len(drums)):
            continue
        attack = level(drums[(t-15)*48:(t+55)*48])
        floor = level(drums[(t-180)*48:(t-40)*48])
        if attack > -50 and attack-floor >= 15:
            gaps.append(t)
            occupied.append(t)
    return gaps
