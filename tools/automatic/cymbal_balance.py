"""Offline level matching on aligned, gain-matched 48 kHz stereo stems."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .cymbal_layers import HATS, CRASH
from .recovery import validate


def _stats(x):
    # RMS power in the upper treble plus stereo side and total cymbal body.
    frames = x[:len(x)//960*960].reshape(-1,960,2)
    f = np.fft.rfft(frames*np.hanning(960)[None,:,None],axis=1)
    body = f[:,90:220]
    return np.stack([np.sum(abs(f[:,220:320])**2,axis=(1,2))*.5,
                     np.sum(abs(body[:,:,0]-body[:,:,1])**2,axis=1)*.25,
                     np.sum(abs(body)**2,axis=(1,2))*.5],axis=1)/172800


def _power(x):
    # Keep attack and ringing energy separate.
    p = _stats(x)
    return np.array([chunk.mean(0) for chunk in np.array_split(p, min(3,len(p)))])


def _fit(source, mix, voice, trims, weights, cost):
    # Exact power for each gain, including phase interactions with the mix.
    target = _power(source)
    base = _power(mix)
    component = _power(voice)
    # A sharp edit on a bright hat can leak into an otherwise empty band.
    if component.mean(axis=0) @ weights < .001*component.sum(axis=1).mean():
        return 0.
    cross = _power(mix+voice)-base-component
    gain = (10**(trims/20)-1)[:,None,None]
    power = base + gain*cross + gain**2*component
    floor = np.maximum(1e-10, target.mean(0)*.002)
    error = 10*np.log10((np.maximum(power,0)+floor)/(target+floor))
    loss = np.mean(np.abs(error)*weights,axis=(1,2)) + cost*abs(trims)
    # Reject changes with negligible improvement.
    best = int(loss.argmin())
    return float(trims[best]) if loss[best]+.04 < loss[0] else 0.


def balance(source, mix, hats, events, crashes, preserved=()):
    """Return a new mix and log. No event edits.

    mix already includes hats and every (ms, note, clip) in crashes at the
    supplied levels. Each clip starts on the hit, with its own rendered tail.
    """
    events = list(events)
    validate(source,events)
    for x in (mix,hats):
        if x.shape!=source.shape or x.dtype.kind!='f' or not np.isfinite(x).all():
            raise ValueError('Expected aligned floating point buses')
    pads = tuple(preserved)
    def protected(t,end):
        return any(t<=p+1250 and end>=p-80 for p in pads)

    output = mix.copy()
    top = sosfiltfilt(butter(6,10200,fs=48000,btype='highpass',output='sos'),
                      hats,axis=0).astype(mix.dtype)
    items = sorted({t for t,n,_ in events if n in HATS})
    changes = []
    # Limit hat correction to its own stroke and fade before the next one.
    for i,t in enumerate(items):
        gap = items[i+1]-t if i+1<len(items) else 300
        end = min(260,gap-5,len(mix)//48-t)
        if end<60 or protected(t-4,t+end):
            continue
        left = max(0,t*48-192)
        region = slice(left,(t+end)*48)
        ms = (np.arange(left,(t+end)*48)-t*48)/48
        ramp = np.interp(ms,[-4,0,end-25,end],[0,1,1,0])[:,None]
        view = slice(t*48,(t+min(180,end-20))*48)
        # Set the broad gain first. Account for it before fitting the top
        # band so the same excess is never charged to both controls.
        wide = 0.
        for bus,kind,grid,weights,cost in (
                (hats,'hat',np.arange(0.,-4.1,-.5),[0,1,1],.07),
                (top,'brightness',np.arange(0.,-16.,-1.),[3,.1,.1],.035)):
            part = bus[region]*ramp
            if kind=='brightness':
                part *= 1+ramp*(10**(wide/20)-1)
            offset = t*48-left
            trim = _fit(source[view],output[view],part[offset:offset+view.stop-view.start],
                        grid,weights,cost)
            if kind=='hat':
                wide = trim
            if trim:
                output[region] += part*(10**(trim/20)-1)
                changes.append(dict(ms=t,voice=kind,db=trim))

    valid = {(t,n) for t,n,_ in events if n in CRASH}
    seen = set()
    for t,n,clip in sorted(crashes,key=lambda r:r[0]):
        if (t,n) not in valid or (t,n) in seen:
            raise ValueError('Unmatched or duplicate crash layer')
        seen.add((t,n))
        if (clip.ndim!=2 or clip.shape[1]!=2 or clip.dtype.kind!='f'
                or not np.isfinite(clip).all() or not len(clip)):
            raise ValueError('Invalid crash layer')
        start = t*48
        part = clip[:len(output)-start]
        if len(part)<4800 or protected(t,t+len(part)/48):
            continue
        # The mix includes all other hits and earlier, already adjusted tails.
        length = min(len(part),14400)
        view = slice(start,start+length)
        trim = _fit(source[view],output[view],part[:length],
                    np.r_[np.arange(0.,-10.1,-.5),np.arange(.5,3.1,.5)],
                    [.25,1.5,1.],.045)
        if trim:
            output[start:start+len(part)] += part*(10**(trim/20)-1)
            changes.append(dict(ms=t,voice='crash',note=n,db=trim))
    return output,changes
