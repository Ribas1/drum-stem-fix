"""Find new crash attacks from audio, without a tempo or a MIDI onset grid."""
import numpy as np
from scipy.signal import find_peaks
from .cymbal_layers import CRASH
from .repeated_cymbals import bands, db, reference, residual


def _mean(x, n):
    c = np.vstack([np.zeros((1,x.shape[1])),x.cumsum(axis=0,dtype=float)])
    return (c[n:]-c[:-n])/n


def onsets(p):
    """Spectral increases shared across bands, including delayed stereo blooms."""
    if len(p)<24:
        return []
    ref = reference(p)
    side = p[:,2]
    stereo = p[:,:2].mean(1)
    def novelty(a):
        pre = _mean(a,6)[:-5]
        post = _mean(a,5)[6:]
        floor = 10**((ref-26)/10)
        return np.median(db(post+floor)-db(pre+floor),axis=1)
    score = .65*novelty(side)+.35*novelty(stereo)
    peaks = find_peaks(score,height=1.1,prominence=.9,distance=7)[0]
    return [int(i+7)*10 for i in peaks]


def evidence(p,t):
    # Include the onset of the direct sound just before a delayed stereo rise.
    x = residual(p,t,185)
    if x is None:
        return
    i = round(t/10)
    before = p[i-7:i-1,2].mean(0)
    mid = p[i+2:i+10,2].mean(0)
    late = p[i+10:i+16,2].mean(0)
    x['lift'] = float(np.median(db(mid)-db(before)))
    x['hold'] = float(db(late.sum())-db(mid.sum()))
    return x


def classify(x,ref):
    if not x:
        return False
    return (x['level']>=max(-85,ref-8) and -7<=x['width']<=-1.6
            and abs(x['pan'])<=10 and -20<=x['bright']<=-4
            and x['rise']>=1.2 and x['lift']>=1.3 and x['hold']>=-3
            and x['attack']>=1 and x['bloom']>=-1.5)


def detect(raw,clean):
    if raw.shape!=clean.shape:
        raise ValueError('Unaligned recordings')
    ref,other = reference(raw),reference(clean)
    hits = []
    for peak in onsets(raw):
        choices = []
        for t in range(peak-50,peak+11,10):
            x = evidence(raw,t)
            if classify(x,ref):
                y = evidence(clean,t)
                if classify(y,other) and abs(x['pan']-y['pan'])<2:
                    score = min(x['attack'],8)+min(x['lift'],8)-abs(t-peak)/20
                    choices.append((score,t,x))
        if not choices:
            continue
        score,t,x = max(choices)
        hit = dict(ms=t,score=round(score,2),pan=x['pan'],level=x['level'],
                   velocity=int(np.clip(round(99+2*(x['level']-ref)),65,116)))
        if hits and t-hits[-1]['ms']<110:
            if score<=hits[-1]['score']:
                continue
            hits.pop()
        hits.append(hit)
    for peak in swells(raw,ref):
        if any(abs(h['ms']-peak)<140 for h in hits):
            continue
        for t in (peak-30,peak-10,peak-50,peak):
            if overlap(raw,t,ref) and overlap(clean,t,other):
                x = evidence(raw,t)
                if abs(x['pan']-evidence(clean,t)['pan'])>2:
                    continue
                if all(abs(h['ms']-t)>=110 for h in hits):
                    hits.append(dict(ms=t,score=round(x['rise'],2),pan=x['pan'],
                                     level=x['level'],swell=True,
                                     velocity=int(np.clip(round(99+2*(x['level']-ref)),65,116))))
                break
    for h in hits:
        t = h['ms']
        if buried(evidence(raw,t),ref) and buried(evidence(clean,t),other):
            h['masked'] = True
    masked_attacks(raw,clean,hits,ref,other)
    # Do not mistake a second independent attack for a delayed tail.
    peaks = onsets(raw)
    for index,t in enumerate(peaks):
        if index+1<len(peaks) and peaks[index+1]-t<215:
            continue
        if not (split_decay(raw,t,ref) and split_decay(clean,t,other)):
            continue
        near = next((h for h in hits if abs(h['ms']-t)<110),None)
        if near is not None:
            if abs(near['ms']-t)<=40:
                near['split_decay'] = True
            continue
        x = evidence(raw,t)
        hits.append(dict(ms=t,score=round(x['lift'],2),pan=x['pan'],
                         level=x['level'],split_decay=True,
                         velocity=int(np.clip(round(99+2*(x['level']-ref)),65,116))))
    return sorted(hits,key=lambda h:h['ms'])


def confident(p,hit,ref):
    t = hit['ms']
    x = evidence(p,t)
    i = t//10
    side = p[i+2:i+16,2].mean(0)
    tone = db(side[2])-db(side[:2].sum())
    strong = (x['level']>=ref-2 and x['bloom']>2 and
              x['hold']>=-.8 and x['lift']>=2.2)
    masked = (tone<-7.5 and x['lift']>=3 and x['hold']>=-1.6 and
              x['attack']>=2 and x['bloom']>=-1 and x['width']>=-4.1)
    growing = x['hold']>=1.5 and x['bloom']>=1.5 and x['level']>=ref-4
    direct = (x['lift']>=6 and x['attack']>=5 and x['level']>=ref-2
              and x['hold']>=-2 and x['bright']<=-4.5)
    # A stereo swell without a comparable direct transient can be a return.
    if x['lift']-x['attack']>12 and x['attack']<4:
        return False
    return bool(strong or masked or growing or direct or hit.get('swell') or hit.get('masked') or hit.get('split_decay'))


def recover(raw,clean,events,pads=(),notes=(49,49)):
    """Use MIDI only for duplicate suppression, never as an onset proposal."""
    if len(notes)!=2 or not set(notes)<=CRASH:
        raise ValueError('Supply two valid crash notes')
    rows = list(map(tuple,events))
    existing = [t for t,n,_ in rows if n in CRASH]
    hits = detect(raw,clean)
    ref = reference(raw)
    for h in hits:
        t = h['ms']
        if any(abs(t-j)<=90 for j in existing):
            h['decision'] = 'existing'
        elif any(-80<=t-j<=1250 for j in pads):
            h['decision'] = 'protected'
        elif not confident(raw,h,ref):
            h['decision'] = 'review'
        else:
            h['decision'] = 'add'
            h['note'] = notes[int(h['pan'] < -1.25)]
            rows.append((t,h['note'],h['velocity']))
    return sorted(rows),hits


def apply(source,clean,events,pads=(),notes=(49,49)):
    """Analyse aligned stereo 48 kHz arrays, preserving the original timing."""
    from .recovery import validate
    events = list(events)
    validate(source,events)
    if clean is not None and clean.shape!=source.shape:
        raise ValueError('Unaligned recordings')
    raw = bands(source)
    other = raw if clean is None else bands(clean)
    return recover(raw,other,events,pads,notes)


def swells(p,ref):
    """Locate slower renewals in the lower two side bands under brighter hats."""
    if len(p)<24:
        return []
    smooth = _mean(p[:,2,:2],7).sum(1)
    before,after = db(smooth[:-12]),db(smooth[12:])
    gain = after-before
    peaks = find_peaks(gain+np.minimum(0,after-ref+10),height=1.2,
                       distance=11,prominence=1)[0]
    return [int(i+5)*10 for i in peaks if gain[i]<6]


def overlap(p,t,ref):
    x = evidence(p,t)
    if not x:
        return False
    return (x['level']>=max(-85,ref-6) and -6<=x['width']<=-1.6
            and abs(x['pan'])<=10 and -22<=x['bright']<=-7
            and x['rise']>=1.35 and x['attack']>=-.8 and x['hold']>=-1.4
            and x['bloom']>=0 and x['floor']>=ref-9 and x['lift']>=-.4)


def buried(x, ref):
    """A direct hit can temporarily narrow the stereo image over a loud tail."""
    return (x is not None and x['floor'] >= ref-6 and x['level'] >= max(-80, ref-5)
            and x['attack'] >= 3 and x['bloom'] >= 1.5 and x['hold'] >= -2.5
            and x['rise'] >= .65 and -6 <= x['width'] <= -1.6
            and -20 <= x['bright'] <= -7 and abs(x['pan']) <= 7)


def masked_attacks(raw, clean, hits, ref, other):
    """Use a separate direct onset search, without lowering the stereo gate."""
    p = raw[:,:2].mean(1).sum(1,keepdims=True)
    rise = db(_mean(p,3)[5:,0])-db(_mean(p,5)[:-3,0])
    peaks = find_peaks(rise, height=2.5, distance=10, prominence=2)[0]
    for i in peaks:
        peak = int(i+6)*10
        for t in (peak,peak-10,peak+10):
            if any(abs(h['ms']-t)<110 for h in hits):
                continue
            x = evidence(raw,t)
            if not buried(x,ref):
                continue
            y = evidence(clean,t)
            if buried(y,other) and abs(x['pan']-y['pan']) < 2:
                hits.append(dict(ms=t,score=round(x['attack'],2),pan=x['pan'],
                                 level=x['level'],masked=True,
                                 velocity=int(np.clip(round(99+2*(x['level']-ref)),65,116))))
                break


def split_decay(p, t, ref):
    """Check whether the highest band fades while the stereo body persists."""
    i = round(t/10)-1
    if i<17 or i+24>len(p):
        return False
    x = evidence(p,t)
    if not x or x['attack']<5 or x['lift']<4 or abs(x['pan'])>9:
        return False
    a,b,c = (p[i+l:i+r,2].mean(0) for l,r in [(0,4),(7,15),(16,24)])
    body = db(b[:2].sum())
    change = db(c[:2].sum())-body
    tilt = db(c[2])-db(c[:2].sum())
    spread = db(b[2])-body-tilt
    return (body>=max(-82,ref-9) and body-db(a[:2].sum())>-.5
            and -1.6<=change<=2.8 and -22<tilt<-4 and spread>=1.8
            and -7<=x['width']<=-1.6 and x['rise']>2)
