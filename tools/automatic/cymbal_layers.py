"""M17. Advisory source-relative plan, operating on a frozen MIDI draft.

Time is in integer milliseconds. Positive pan means more energy on the left.
No fitted kit classifier or listening labels are needed.
"""
from collections import defaultdict
import numpy as np
from scipy import signal
from .recovery import validate

HATS = {21, 24, 25, 42, 44, 46}
CRASH = {49, 57, 86, 98, 110}
METAL = HATS | CRASH | {51, 52, 53, 55, 59, 60, 93}


def measure(source, times):
    """High-band stereo RMS, balance, and side RMS before, during and after."""
    sos = signal.butter(4, (6500, 15500), fs=48000, btype='bandpass', output='sos')
    high = signal.sosfilt(sos, source, axis=0).astype('f')

    def db(x):
        return 10*np.log10(1e-12+np.mean(x*x))

    def view(t, a, b):
        y = high[max(0,t+a)*48:(t+b)*48]
        if not len(y):
            return [-120., 0., -120.]
        return [db(y), db(y[:,0])-db(y[:,1]), db((y[:,0]-y[:,1])*.5)]

    return np.array([[view(t,a,b) for a,b in
                      [(-70,-12), (0,40), (85,195), (205,270), (275,335)]]
                     for t in times], dtype=float).reshape(-1,5,3)


def timeline(events):
    return sorted({t for t,n,_ in events if n in METAL})


def qualifies(row):
    """Require a new attack followed by a broad, rising stereo tail."""
    level, _, side = row.T
    return (level[1]-level[0] > 3 and side[2]-side[0] > 3
            and side[2]-side[1] > 1 and side[2]-level[2] > -5.8
            and level[2]-level[1] > -4 and level[2] > -78)


def propose(events, raw, clean, duration_ms, preserved=()):
    ts = timeline(events)
    if any(x.shape!=(len(ts),5,3) or not np.isfinite(x).all() for x in (raw,clean)):
        raise ValueError('Misaligned or invalid features')
    by_note = defaultdict(list)
    for t,n,v in events:
        by_note[n].append(t)
    def near(t, notes, limit):
        return any(abs(t-u)<=limit for n in notes for u in by_note[n])

    # Require both sources to support the layer. The preclean is correlated
    # with the original, so also require recurring evidence within the song.
    candidates = []
    for i,t in enumerate(ts):
        if (t<75 or t+270>=duration_ms or any(abs(u-t)<1200 for u in preserved)
                or (i+1<len(ts) and ts[i+1]-t<200)
                or not near(t,HATS,0) or not near(t,{38,40},16)
                or near(t,METAL-HATS,100)):
            continue
        if not (qualifies(raw[i]) and qualifies(clean[i])):
            continue
        if abs(raw[i,2,1]-clean[i,2,1])>.8:
            continue
        candidates.append(i)

    hats = np.array([not near(t, {38,40} | (METAL-HATS),40) for t in ts])
    layers = []
    for i in candidates:
        t = ts[i]
        peers = [j for j in candidates if 320<=abs(ts[j]-t)<=8500
                 and abs(raw[j,2,1]-raw[i,2,1])<1.6
                 and abs(raw[j,2,0]-raw[i,2,0])<5]
        if len(peers)<2:
            continue
        group = [i]+peers
        pan = float(np.median(raw[group,2,1]))
        # Reject the narrow stereo decay of repeated hat/snare controls.
        # Compare side energy with independent local hats when available.
        width = raw[group,2,2]-raw[group,2,0]
        if np.median(width)<-4.3:
            continue
        local = hats & (np.abs(np.asarray(ts)-t)<=8500)
        if local.sum()<3 or raw[i,2,2]<np.median(raw[local,2,2])+1:
            continue
        if abs(pan)<.5:
            continue
        # The attack may contain snare and kick. Use later energy and shrink
        # deviations toward the local median to limit bleed-driven accents.
        tail = .7*raw[:,2,0]+.3*raw[:,2,2]
        accent = float(np.clip(.7*(tail[i]-np.median(tail[group])), -4, 4))
        note = 110 if pan<0 else 49
        layers.append(dict(ms=t,note=note,peers=len(peers),pan_db=round(pan,2),
                           accent_db=round(accent,2),velocity=round(104+accent*2)))
    # A closed hat can mask a crash attack. Compare the later ring with
    # already present crashes in this recording, excluding later attacks.
    def rings(x,i):
        level,pan,side = x[i].T
        return (level[1]-level[0]>4 and level[3]-level[2]>-3
                and level[3]-level[1]>-7 and side[3]-side[2]>-3
                and side[3]-level[3]>-4.6 and side[3]-side[0]>4
                and pan[2]*pan[3]>0 and abs(pan[3])>=1.5 and level[3]>-78)

    exposed = [i for i,t in enumerate(ts)
               if t>=75 and t+270<duration_ms
               and (i+1==len(ts) or ts[i+1]-t>=280)
               and not any(t+25<u<t+270 for u,n,v in events)
               and rings(raw,i) and rings(clean,i)]
    references = [i for i in exposed if near(ts[i],CRASH,0)]
    existing = {r['ms'] for r in layers}
    for i in exposed:
        t = ts[i]
        if (t in existing or not near(t,{42},0) or not near(t,{38,40},16)
                or near(t,METAL-HATS,100) or any(abs(u-t)<1200 for u in preserved)):
            continue
        peers = [j for j in references
                 if abs(raw[j,3,1]-raw[i,3,1])<=2
                 and abs(raw[j,3,0]-raw[i,3,0])<=4]
        if len(peers)<3:
            continue
        pan = float(raw[i,3,1])
        accent = float(np.clip(.7*(raw[i,3,0]-np.median(raw[peers,3,0])),-4,4))
        layers.append(dict(ms=t,note=110 if pan<0 else 49,peers=len(peers),
                           pan_db=round(pan,2),accent_db=round(accent,2),
                           velocity=round(104+accent*2),cue='late ring'))
    return sorted(layers,key=lambda r:r['ms'])


def plan(source, clean, events, preserved=()):
    rows = list(events)
    validate(source,rows)
    if clean.shape!=source.shape:
        raise ValueError('Unaligned preclean')
    validate(clean,())
    ts = timeline(rows)
    return propose(rows,measure(source,ts),measure(clean,ts),len(source)/48,preserved)


def level_plan(events, raw, clean, rendered, layers, preserved=()):
    """Bound cymbal bus adjustments relative to each recording's median.

    Return per-onset dB trims and broadband targets for newly rendered crash
    samples. Loudness calibration comes from the unchanged backing kit.
    """
    times = timeline(events)
    if any(x.shape!=(len(times),5,3) or not np.isfinite(x).all()
           for x in (raw,clean,rendered)):
        raise ValueError('Expected aligned measurements')
    if len(times)<8:
        return [], []
    notes = defaultdict(set)
    for t,n,_ in events:
        notes[t].add(n)
    new = {r['ms']:r for r in layers}
    centers = [np.median(x[:,1,0]) for x in (raw,clean,rendered)]
    aligned = [x[:,:,0]-v for x,v in zip((raw,clean,rendered),centers)]
    reference = (aligned[0]+aligned[1])/2
    trims, additions = [], []
    for i,t in enumerate(times):
        if any(abs(u-t)<1200 for u in preserved):
            continue
        if t in new:
            r = new[t]
            # Calibrate the typical tail of this voice to the current kit,
            # allowing part of the observed energy to come from other drums.
            peers = [j for j,u in enumerate(times) if abs(t-u)<=8500 and u in new
                     and new[u]['note']==r['note']]
            nominal = np.median(reference[peers,2])+centers[2]
            additions.append(dict(**r,tail_db=round(float(nominal),2)))
            continue
        gap = times[i+1]-t if i+1<len(times) else 500
        crash = bool(notes[t] & CRASH)
        if gap<100 or (crash and gap<205):
            continue
        if not crash:
            if not notes[t] & HATS:
                continue
            if any(abs(u-t)<65 and n in (36,38,40,41,43,45,47,48,50)
                   for u,n,_ in events):
                continue
            if raw[i,1,0]-raw[i,0,0]<4:
                continue
        band = 2 if crash else 1
        errors = [a[i,band]-aligned[2][i,band] for a in aligned[:2]]
        if (min(abs(z) for z in errors)<1.25 or errors[0]*errors[1]<=0
                or abs(errors[0]-errors[1])>3 or raw[i,band,0]<-75):
            continue
        correction = float(np.clip(np.mean(errors)*.68,-3.5,3.5))
        trims.append(dict(ms=t,voice='crash' if crash else 'hat',
                          db=round(correction,2),gap=int(gap)))
    return trims, additions


def envelope(frames, trims, voice):
    """Apply trims only to an isolated voice, releasing before its next hit."""
    gain = np.ones(frames,dtype='f')
    for r in trims:
        if r['voice']!=voice:
            continue
        t = r['ms']
        length = min(r['gap']-6,650 if voice=='crash' else 220)
        start = max(0,t*48-240)
        region = gain[start:(t+length)*48]
        ms = (np.arange(len(region))+start)/48-t
        db = np.interp(ms,[-5,0,.7*length,length],[0,r['db'],r['db'],0])
        region *= 10**(db/20)
    return gain


def calibrate(samples, additions):
    """Measure each isolated kit strike before setting its relative level."""
    if len(samples)!=len(additions):
        raise ValueError('Expected one sample per addition')
    if not additions:
        return []
    levels, offsets = [], []
    for clip in samples:
        if len(clip)<12960 or clip.ndim!=2 or clip.shape[1]!=2 or not np.isfinite(clip).all():
            raise ValueError('Incomplete stereo strike')
        power = np.mean(clip[:12960].astype(float)**2)
        if power<1e-10:
            raise ValueError('Silent strike')
        level = 10*np.log10(power)
        levels.append(level)
        offsets.append(level-measure(clip,[0])[0,2,0])
    # A layer shares the measured source energy with the existing hat.
    compensation = np.clip(np.median(offsets),2,9)-3
    return [float(np.clip(r['tail_db']+compensation+r['accent_db']-level,-8,8))
            for r,level in zip(additions,levels)]


def balance_pairs(base, hats, new, events, raw, clean, rendered, layers):
    """Match the sum in the sustain window by reducing only overlapping hats.

    Search actual stereo waveforms so correlated energy is counted once.
    Leave the snare, kick and the relative crash accents alone.
    """
    if not (base.shape==hats.shape==new.shape):
        raise ValueError('Unaligned stems')
    if not layers:
        return []
    ts = timeline(events)
    center = np.median(rendered[:,1,0])
    target = np.mean([x[:,2,0]-np.median(x[:,1,0]) for x in (raw,clean)],axis=0)+center
    sos = signal.butter(4,(6500,15500),fs=48000,btype='bandpass',output='sos')
    result = []
    for layer in layers:
        t = layer['ms']
        i = ts.index(t)
        gap = ts[i+1]-t if i+1<len(ts) else 500
        if gap<200:
            continue
        def tail(x):
            return signal.sosfilt(sos,x[t*48:(t+195)*48],axis=0)[85*48:]
        mix = tail(base)+tail(new)
        hat = tail(hats)
        def loss(trim):
            z = mix+(10**(trim/20)-1)*hat
            db = 10*np.log10(1e-12+np.mean(z*z))
            return abs(db-target[i])+.08*abs(trim)
        best = min(np.arange(0.,-4.6,-.5),key=loss)
        if loss(0)-loss(best)>.35:
            result.append(dict(ms=t,voice='hat',db=float(best),gap=int(gap)))
    return result


def render_delta(source, clean, base, hats, cymbals, events, sampler, preserved=()):
    """Return candidate MIDI, a stereo audio delta and a reproducible gain log.

    All inputs are aligned 48 kHz stereo. The hat and cymbal buses must use
    the same gain as base. sampler receives a list of additions and returns
    a separate stereo strike starting at frame zero for each, in order.
    Match loudness and add the backing only after this step.
    """
    rows = list(events)
    preserved = tuple(preserved)
    validate(source,rows)
    for x in (clean,base,hats,cymbals):
        if x.shape!=source.shape:
            raise ValueError('Unaligned stems')
        validate(x,())
    times = timeline(rows)
    raw,pre,ref = [measure(x,times) for x in (source,clean,base)]
    proposals = propose(rows,raw,pre,len(source)/48,preserved)
    trims,additions = level_plan(rows,raw,pre,ref,proposals,preserved)
    samples = list(sampler([r.copy() for r in additions])) if additions else []
    gains = calibrate(samples,additions)
    delta = np.zeros_like(base)
    for hit,clip,gain in zip(additions,samples,gains):
        offset = hit['ms']*48
        # A supplied clip is isolated, not the next sample in a bank.
        strike = clip[:144000].astype('f',copy=True)
        fade = min(len(strike)-12960,24000)
        if fade:
            strike[-fade:] *= np.linspace(1,0,fade)[:,None]
        region = delta[offset:offset+len(strike)]
        region += strike[:len(region)]*10**(gain/20)
        hit['trim_db'] = round(gain,3)
    trims.extend(balance_pairs(base,hats,delta,rows,raw,pre,ref,additions))
    for voice,bus in [('hat',hats),('crash',cymbals)]:
        delta += (envelope(len(base),trims,voice)-1)[:,None]*bus
    # Keep protected source passages free of release tails.
    for t in preserved:
        start = max(0,t*48-4800)
        region = delta[start:(t+1200)*48]
        ms = (start+np.arange(len(region)))/48-t
        region *= np.interp(ms,[-100,-70,1130,1200],[1,0,0,1])[:,None]
    edits = {(r['ms'],r['voice']):r['db'] for r in trims}
    result = []
    for t,n,v in rows:
        kind = 'hat' if n in HATS else 'crash' if n in CRASH else None
        gain = edits.get((t,kind),0)
        result.append((t,n,int(np.clip(round(v+gain*2),1,127))))
    result.extend((r['ms'],r['note'],r['velocity']) for r in additions)
    validate(source,result)
    return sorted(result),delta,dict(layers=additions,trims=trims)
