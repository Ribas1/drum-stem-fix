"""Offline recovery of fresh crashes over decaying cymbals, stereo 48 kHz."""
import numpy as np
from .cymbal_layers import HATS, CRASH, METAL
from .recovery import validate


def bands(audio):
    """10 ms hop, 20 ms frames. Keep L/R and side power in three bands."""
    if audio.ndim != 2 or audio.shape[1]!=2 or audio.dtype.kind!='f' or not np.isfinite(audio).all():
        raise ValueError('Expected finite stereo floating point audio')
    if len(audio)<960:
        raise ValueError('Need at least 20 ms')
    frames = np.lib.stride_tricks.sliding_window_view(audio,960,axis=0)[::480]
    window = np.hanning(960)
    result = []
    for i in range(0,len(frames),512):
        z = np.fft.rfft(frames[i:i+512]*window,axis=-1)[:,:,90:340]
        side = (z[:,0:1]-z[:,1:2])*.5
        power = abs(np.concatenate([z,side],axis=1))**2
        result.append(np.add.reduceat(power,[0,50,130],axis=-1)/172800.)
    return np.concatenate(result)


def db(power):
    return 10*np.log10(np.maximum(power,1e-14))


def residual(power, t, gap):
    """Estimate the pre-strike decay in dB/s and subtract in linear power."""
    i = round(t/10)
    end = min(23,(gap-15)//10)
    if i<17 or end<13 or i+end>len(power):
        return None
    before = np.mean(power[i-7:i-1],axis=0)
    earlier = np.mean(power[i-15:i-9],axis=0)
    slope = np.clip((db(before)-db(earlier))/.08,-38.,0.)
    # Do not project a rapid volume dip as an indefinitely steep decay.
    decay = .55*slope+.45*np.median(slope)
    age = (np.arange(end)+4.5)[:,None,None]*.01
    predicted = before*10**(age*decay/10)
    observed = power[i-1:i+end-1]
    direct = np.maximum(0.,observed.mean(0)-predicted.mean(0))
    late = np.mean(observed[7:],0)
    wash = np.mean(predicted[7:],0)
    fresh = np.maximum(late-wash,0.)
    lr = fresh[:2].sum(1)
    side = fresh[2].sum()
    early = observed[:4].mean(0)
    gain = db(late[2])-db(wash[2])
    return dict(level=float(db(lr.mean())),pan=float(db(lr[0])-db(lr[1])),
                width=float(db(side)-db(lr.mean())),rise=float(np.median(gain)),
                bloom=float(db(late[2].sum())-db(early[2].sum())),
                attack=float(db(early[:2].sum())-db(before[:2].sum())),
                bright=float(db(fresh[2,2])-db(fresh[2,:2].sum())),
                body=float(db(direct[:2].sum()/2)),
                floor=float(db(before[:2].sum()/2)),
                sustain=float(db(late[:2].sum())-db(early[:2].sum())))


def reference(power):
    return float(np.percentile(db(power[:,:2].sum(2).mean(1)),85))


def strike(x, ref):
    """Require evidence of a reset and a broad, sustained side component."""
    return (x is not None and x['level'] >= max(-80,ref-3.5)
            and -6.5 <= x['width'] <= -1.6 and abs(x['pan']) <= 6
            and -16 <= x['bright'] <= -3.4 and x['rise'] >= .75
            and x['bloom'] >= -.35 and x['attack'] >= 1.5
            and x['sustain'] >= -4.5)


def anchors(rows):
    groups = []
    for t,n,_ in sorted(rows):
        if not groups or t-groups[-1][0][0]>26:
            groups.append([])
        groups[-1].append((t,n))
    for j,group in enumerate(groups):
        t = next((t for t,n in group if n in HATS),group[0][0])
        gap = groups[j+1][0][0]-t if j+1<len(groups) else 250
        yield t,{n for _,n in group},gap


def candidates(raw, clean, rows, pads=()):
    refs = reference(raw),reference(clean)
    existing = sorted((t,n) for t,n,_ in rows if n in CRASH)
    proposed = []
    for t,notes,gap in anchors(rows):
        if not notes & (HATS|{36,38}) or notes & (METAL-HATS):
            continue
        if any(-3100 <= t-p <= 1350 for p in pads):
            continue
        if any(abs(t-j)<150 for j,_ in existing):
            continue
        x,y = (residual(view,t,gap) for view in (raw,clean))
        if strike(x,refs[0]) and strike(y,refs[1]) and abs(x['pan']-y['pan'])<2:
            proposed.append(dict(ms=t,notes=sorted(notes),gap=gap,**x))
    return proposed


def assign(pan, previous):
    """Keep ambiguous hits on the same side. Switch only on clear evidence."""
    if abs(pan)<1.25:
        return previous
    return 49 if pan>0 else 110


def plan(raw, clean, baseline, rows, pads=()):
    """Plan a conservative second pass using band matrices and frozen MIDI."""
    if raw.shape != clean.shape or raw.shape != baseline.shape:
        raise ValueError('Unaligned band matrices')
    known = [(t,n) for t,n,_ in rows if n in (49,110)]
    ref = reference(baseline)
    offset = np.clip(ref-reference(raw),-6,6)
    result = []
    for hit in candidates(raw,clean,rows,pads):
        t = hit['ms']
        if t<200 or t+250>(len(raw)+1)*10 or (result and t-result[-1]['ms']<150):
            continue
        if not known:
            break
        anchor,n = min(known,key=lambda a:abs(t-a[0]))
        if abs(t-anchor)>1100:
            continue
        if result and anchor<result[-1]['ms']<t:
            n = result[-1]['note']
        base = residual(baseline,t,hit['gap'])
        target = hit['level']+offset
        room = target-base['level']
        if room < -.6 or (room < 1 and hit['bloom']<2):
            continue
        note = assign(hit['pan'],n)
        velocity = int(np.clip(round(99+2*(target-ref)),80,114))
        result.append(dict(ms=t,note=note,velocity=velocity,gap=hit['gap'],
                           target_db=float(target),pan_db=hit['pan'],
                           relation='repeat' if n==note else 'switch'))
    return result


def render(baseline, hats, rows, hits, samples):
    """Fit isolated kit samples in context. Return MIDI, audio and decisions.

    hats is the aligned, post-gain hat contribution in baseline. samples yields
    one stereo 48 kHz isolated crash per planned hit in chronological order.
    """
    validate(baseline,rows)
    if baseline.shape != hats.shape or not np.isfinite(hats).all():
        raise ValueError('Unaligned hats')
    audio = baseline.copy()
    events = list(map(tuple,rows))
    log = []
    previous = -150
    for hit,sample in zip(hits,samples,strict=True):
        t = hit['ms']
        start = t*48
        if t-previous<150 or start<9600 or start+12000>len(audio):
            raise ValueError('Invalid hit spacing or bounds')
        previous = t
        validate(sample,[])
        if len(sample)<12000 or not np.any(sample[:12000]):
            raise ValueError('Missing crash attack')
        clip = sample[:min(len(audio)-start,144000)].copy()
        fade = min(len(clip)//4,24000)
        clip[-fade:] *= np.linspace(1,0,fade)[:,None]
        window = audio[start-9600:start+12000]
        hat = hats[start-9600:start+12000]
        gap = hit['gap']
        length = min(220,gap-6)
        mask = np.interp(np.arange(-9600,12000)/48,
                         [-5,0,.7*length,length],[0,1,1,0])[:,None]
        has_hat = any(n in HATS and j==t for j,n,_ in rows)
        def error(x):
            return abs(residual(bands(x),200,gap)['level']-hit['target_db'])
        before = error(window)
        best = None
        for trim in ([0,-2,-4,-6] if has_hat else [0]):
            test = window+hat*mask*(10**(trim/20)-1)
            for gain in range(-16,7):
                candidate = test.copy()
                count = min(len(clip),12000)
                candidate[9600:9600+count] += clip[:count]*10**(gain/20)
                err = error(candidate)
                score = err+.025*abs(trim)+.035*abs(gain+4)
                if best is None or score<best[0]:
                    best = score,err,trim,gain
        _,err,trim,gain = best
        if err>min(1.0,before+.25) or gain==-16:
            continue
        window += hat*mask*(10**(trim/20)-1)
        audio[start:start+len(clip)] += clip*10**(gain/20)
        events.append((t,hit['note'],hit['velocity']))
        log.append(dict(hit,hat_db=trim,trim_db=gain,before=before,after=err))
    validate(audio,events)
    return sorted(events),audio,log
