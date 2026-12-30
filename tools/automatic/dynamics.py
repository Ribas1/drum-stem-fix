"""Conservative source-relative attack and sustain edits on isolated buses."""
import numpy as np
from scipy.signal import butter,sosfilt
from .recovery import validate
from .transcription_audit import FAMILY

BANDS = {'kick':(42,125),'snare':(160,850),'tom':(85,310),
         'closed hat':(8500,15500),'open hat':(7800,15000),
         'ride':(3800,10000),'crash':(4500,10500)}


def _gain(target,mix,voice,cap):
    # Evaluate actual summed power, including the interaction with the bed.
    power = np.mean(voice*voice)
    base = np.mean(mix*mix)
    goal = np.mean(target*target)
    if min(base,goal)<1e-10 or power<.20*base:
        return 0.
    grid = np.arange(-cap,cap+.1,.5)
    delta = 10**(grid/20)-1
    predicted = base+2*delta*np.mean(mix*voice)+delta**2*power
    error = abs(10*np.log10(np.maximum(predicted,1e-14)/goal))
    idx = np.argmin(error+.16*abs(grid))
    return float(grid[idx]) if error[len(grid)//2]-error[idx]>.7 else 0.


def match(source,mix,rows,buses,preserved=()):
    """buses yields (set of notes, aligned post-gain audio) pairs."""
    validate(source,rows)
    if source.shape!=mix.shape or mix.dtype.kind!='f' or not np.isfinite(mix).all():
        raise ValueError('Invalid drum render')
    out = mix.copy()
    seen,log = set(),[]
    for notes,bus in buses:
        if bus.shape!=mix.shape or bus.dtype.kind!='f' or not np.isfinite(bus).all():
            raise ValueError('Invalid isolated signal')
        if seen.intersection(notes) or not set(notes)<=FAMILY.keys():
            raise ValueError('Overlapping or unknown note mapping')
        seen.update(notes)
        times = sorted((t,n) for t,n,_ in rows if n in notes)
        for i,(t,n) in enumerate(times):
            # Leave simultaneous voices on a shared bus alone.
            if i and t-times[i-1][0]<50:
                continue
            gap = times[i+1][0]-t if i+1<len(times) else 500
            label = FAMILY[n]
            length = min(gap-6,360 if label in ('crash','ride','open hat') else 220,
                         len(out)//48-t)
            if length<90 or any(t-5<=p+1250 and t+length>=p-80 for p in preserved):
                continue
            start = max(0,t*48-240)
            stop = (t+length)*48
            region = slice(start,stop)
            sos = butter(3,BANDS[label],fs=48000,btype='bandpass',output='sos')
            offset = t*48-start
            x,y,z = [sosfilt(sos,s[region],axis=0)[offset:] for s in (source,out,bus)]
            def fit(l,r,cap):
                a = slice(l*48,r*48)
                return _gain(x[a],y[a],z[a],cap)
            front = fit(2,45,2)
            tail = fit(65,length-15,3) if length>=130 else front
            # Low tom resonance overlaps the kick. Veto a tail edit when
            # the wider low-mid band disagrees or another shell enters it.
            if label=='tom' and tail:
                last = min(length-15,150)
                collision = any(0<j-t<150 and FAMILY.get(m) in ('kick','tom','snare')
                                for j,m,_ in rows)
                if collision or last<110:
                    tail = 0.
                else:
                    check = butter(3,(135,590),fs=48000,btype='bandpass',output='sos')
                    sx,sy,sz = [sosfilt(check,s[region],axis=0)[offset+80*48:offset+last*48]
                                for s in (source,out,bus)]
                    confirm = _gain(sx,sy,sz,3)
                    tail = np.sign(tail)*min(abs(tail),abs(confirm)) if tail*confirm>0 else 0.
            if not (front or tail):
                continue
            ms = (np.arange(start,stop)-t*48)/48
            db = np.interp(ms,[-5,0,38,65,length-20,length],[0,front,front,tail,tail,0])
            change = bus[region]*(10**(db[:,None]/20)-1)
            if np.max(abs(out[region]+change))>.975:
                continue
            out[region] += change
            log.append(dict(ms=t,note=n,attack_db=front,sustain_db=tail))
    return out,log
