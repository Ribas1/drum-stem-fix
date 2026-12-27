"""Read-only listening prompts for a held-out stereo 48 kHz performance."""
import numpy as np
from scipy import signal


def candidates(source, events, voices=(), preserved=()):
    """Flag coincidences for review, never change the transcript or estimate accuracy."""
    if (source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != 'f'
            or len(source)<4800 or not np.isfinite(source).all()):
        raise ValueError('Expected finite stereo floating point audio of at least 100 ms')
    times = sorted({t for t,_,_ in events}.union(preserved))
    if any(t < 0 or t*48 >= len(source) for t in times):
        raise ValueError('Onset outside recording')
    orphan = []
    # Independent onset cue. Requiring a local rise suppresses steady wash.
    for name,lo,hi in [('low',45,145), ('body',150,850), ('high',5000,16000)]:
        sos = signal.butter(3,(lo,hi),btype='bandpass',fs=48000,output='sos')
        y = signal.sosfilt(sos,source,axis=0)
        frames = y[:len(y)//240*240].reshape(-1,480)
        db = 10*np.log10(1e-14+np.mean(frames**2,axis=1))
        del frames, y
        threshold = max(-52.,float(np.percentile(db,95))-8)
        peaks = signal.find_peaks(db,height=threshold,prominence=8,
                                  distance=15,wlen=35)[0]
        for i in peaks:
            t = int(i*5)
            if i<9 or min((abs(u-t) for u in times),default=1000)<=60:
                continue
            rise = float(db[i]-np.median(db[i-9:i-3]))
            if rise>=12:
                orphan.append((t,name,round(float(db[i]),1),round(rise,1)))
    close = []
    last = {}
    for t,n,_ in sorted(events):
        if n in last and t-last[n]<=75:
            close.append((t,n,t-last[n]))
        last[n]=t
    disputed = []
    for row in voices:
        a,b = row.get('raw') or {},row.get('clean') or {}
        if (a.get('confident') and b.get('confident') and a['note']==b['note']
                and a['note']!=row['selected'] and not row.get('overlap')):
            disputed.append((row['ms'],row['selected'],a['note']))
    return dict(unmatched=sorted(orphan), close=close, conflicting=disputed)


def isolated_prompts(raw, clean, events, preserved=()):
    """Propose source auditions only where two bands agree across both views.

    The cleaned signal derives from the source and is not independent proof.
    Leave room on both sides for an isolated crossfade. Do not edit MIDI.
    """
    occupied = sorted([t for t,_,_ in events] + list(preserved))
    matches = sorted((t,band) for t,band,_,_ in raw['unmatched']
                     if any(abs(u-t)<=10 and band==name
                            for u,name,_,_ in clean['unmatched']))
    result = []
    for t,band in matches:
        if result and t-result[-1] < 1000:
            continue
        if not any(t<=u<=t+15 and name!=band for u,name in matches):
            continue
        if any(t-300<u<t+600 for u in occupied):
            continue
        result.append(t)
    return result
