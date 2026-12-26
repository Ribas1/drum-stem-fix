"""Match exposed metal tails using kit-only audio. No new MIDI attacks."""
import numpy as np
from scipy import signal,ndimage


def curve(a):
    high = signal.sosfilt(signal.butter(3,(5800,15500),fs=48000,btype='bandpass',
                                        output='sos'),a,axis=0)
    power = (high[:len(high)//480*480].reshape(-1,480,2)**2).mean(axis=(1,2))
    return ndimage.gaussian_filter1d(power,2)


def restore(kit, source, clean, rows, templates, reports):
    if not kit.shape==source.shape==clean.shape or kit.ndim!=2 or kit.shape[1]!=2:
        raise ValueError('Aligned stereo required')
    src,pre,render = map(curve,(source,clean,kit))
    out = kit.copy()
    # Relative treble reference reduces sensitivity to mastering level.
    reference = np.percentile(render,95)
    def normalize(x):
        return x*reference/max(1e-12,np.percentile(x,95))
    target = np.minimum(normalize(src),normalize(pre))
    chokes = {r['ms']:r['choke_ms'] for r in reports if 'choke_ms' in r}
    metal = sorted((t,n) for t,n,v in rows if n in (24,25,42,44,46,49,51,52,53,55,57,59))
    applied = []
    for i,(t,n) in enumerate(metal):
        if n not in templates or t in chokes:
            continue
        limit = metal[i+1][0]-t if i+1<len(metal) else 1000
        length = min(len(templates[n])//480,limit//10,len(src)-t//10-1)
        if length<28:
            continue
        region = slice(t//10,t//10+length)
        difference = target[region]-render[region]
        gate = (target[region] > reference*.016) & (target[region]>render[region]*2.5)
        if np.count_nonzero(gate[9:]) < 10:
            continue
        patch = templates[n][:length*480].copy()
        energy = curve(patch)
        gain = np.sqrt(np.maximum(0,difference)/np.maximum(energy,1e-10))
        gain = ndimage.gaussian_filter1d(np.minimum(gain,3.8)*gate,2.5)
        gain[:5]=0
        gain[5:10]*=np.linspace(0,1,5)
        gain[-6:]*=np.linspace(1,0,6)
        weights = np.interp(np.arange(len(patch))/480,np.arange(length),gain)
        out[t*48:t*48+len(patch)] += patch*weights[:,None]
        applied.append(dict(ms=t, note=n, length_ms=length*10, gain=float(gain.max())))
    return out,applied
