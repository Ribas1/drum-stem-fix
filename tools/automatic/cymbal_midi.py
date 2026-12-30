"""MIDI-only cymbal refit. No waveform is copied to the output."""
from collections import Counter
import numpy as np
from scipy.signal import find_peaks
from .cymbal_context import frames, SHELL, _db, _unit
from .recovery import validate


def bands(p):
    # 20 ms stereo power blocks, retaining attack/body and treble separately.
    x = p[:len(p)//4*4,:2,4:].reshape(-1,4,2,4,2)
    return x.sum(-1).mean(1).reshape(-1,8)


def weak(raw, clean):
    """Look for a second, softer increase above a decaying wash."""
    def score(p):
        y = p[:,:2,4:].mean(1)
        floor = max(1e-10,np.percentile(y,90)*.005)
        def block(start,end):
            z = np.pad(y,((18,18),(0,0)),mode='edge')
            return _db(np.mean([z[18+i:18+i+len(y)] for i in range(start,end)],0)+floor)
        prev,base,new = block(-16,-9),block(-8,-1),block(2,10)
        lift = np.median(new-base,1)
        trend = np.median(base-prev,1)
        return np.minimum(lift,lift-trend*.65)
    s = np.minimum(score(raw),score(clean))
    return [(int(i)*5,float(s[i])) for i in find_peaks(s,height=1.35,
            prominence=1.6,distance=14)[0] if 16<i<len(s)-16]


def _signature(x):
    y = np.maximum(0,x[3:]-np.median(x[:3],0)*.8)
    return _unit(np.r_[y.sum(0)**.4,y.sum(1)**.4])


def refit(raw,clean,events,observations,bank,gain=1.,protected=()):
    """Fit candidate MIDI actions to a running estimate of ringing energy."""
    if raw.shape!=clean.shape or gain<=0:
        raise ValueError('Expected aligned views and positive kit gain')
    events = list(map(tuple,events))
    target = bands(raw)
    size = len(target)
    families = {n:g for (n,v),(g,_,_) in bank.items()}
    templates = {k:bands(frames(x[:48000]))*gain**2 for k,(g,_,x) in bank.items()}
    keys = [k for k in templates if families[k[0]]!='shell']
    if not keys:
        raise ValueError('Missing cymbal samples')
    length = min(map(len,templates.values()))
    library = np.stack([templates[k][:length] for k in keys])
    names = np.array([families[n] for n,v in keys])
    def nearest(n,v):
        return min((k for k in templates if k[0]==n),key=lambda k:abs(k[1]-v))
    def locked(t):
        return any(abs(t-u)<350 for u in protected)
    ringing = np.zeros_like(target)
    def place(t,k):
        i = t//20
        part = ringing[i:i+length]
        part += templates[k][:len(part)]
    fixed, groups = [], {}
    for t,n,v in sorted(events):
        if n in SHELL or n not in families or locked(t):
            fixed.append((t,n,v))
            if n in families:
                place(t,nearest(n,v))
        else:
            anchor = next((u for u in reversed(groups) if t-u<=24),t)
            groups.setdefault(anchor,[]).append((t,n,v))
    hits = [o for o in observations if o['state']=='strike']
    # Learn from unmasked examples, including their envelope and stereo image.
    anchors = []
    for o in hits:
        i = o['ms']//20
        if o.get('confident') and not o['shell'] and 3<=i<size-8 and not locked(o['ms']):
            anchors.append((o['ms'],o['family'],_signature(target[i-3:i+8])))
    proposals = {}
    for t,score in [(o['ms'],o['lift']) for o in hits if o.get('confident')]+weak(raw,clean):
        if locked(t) or any(abs(u-t)<70 for u in groups):
            continue
        if any(abs(u-t)<45 for u,n,v in fixed):
            continue
        if score<4 and not any(90<t-u<650 for u in groups):
            continue
        proposals[t] = score
        groups[t] = []
    result,log = list(fixed),[]
    exemplars = []
    for u,f,s in anchors:
        j = u//20
        part = target[j:j+8]
        idx = np.flatnonzero(names==f)
        if len(idx):
            err = abs(_db(library[idx,:8]+1e-10)-_db(part+1e-10)).mean((1,2))
            exemplars.append((u,s,keys[idx[err.argmin()]][0]))
    for t,old in sorted(groups.items()):
        i = t//20
        if i<3 or i+8>=size or len(old)>2:
            result.extend(old)
            for u,n,v in old:
                place(u,nearest(n,v))
            continue
        o = min(hits,key=lambda r:abs(t-r['ms']),default=None)
        if o and abs(t-o['ms'])>28:
            o = None
        sig = _signature(target[i-3:i+8])
        peers = sorted([(float(sig@s),f) for u,f,s in anchors if abs(u-t)>500 and sig@s>.975],
                       reverse=True)[:7]
        votes = Counter(f for _,f in peers)
        prior = {f for f,c in votes.items() if c>=3 and c>=len(peers)*.65}
        if o and o.get('confident'):
            prior.add(o['family'])
        learned = Counter(n for u,s,n in exemplars if abs(t-u)>500 and sig@s>.974)
        favorites = {n for n,c in learned.items() if c>=2}
        if not old and t in proposals:
            previous = [n for u,n,v in result if 80<t-u<650 and n in families and n not in SHELL]
            if previous and proposals[t]>=2.2:
                prior.add(families[previous[-1]])
        if not old and not prior:
            continue
        end = min(length,size-i,30)
        window = target[i:i+end]
        base = ringing[i:i+end]
        # Correct the estimated tail for song-specific room and damping.
        ratio = (target[i-3:i].mean()+1e-10)/(ringing[i-3:i].mean()+1e-10)
        bed = base*np.clip(ratio,.55,1.6)
        weights = np.exp(-np.arange(end)/7)
        nxt = next((u for u in sorted(groups) if u>t+40 and groups[u]),None)
        if nxt:
            weights[max(2,(nxt-t)//20):] *= .18
        weights /= weights.sum()
        floor = max(1e-10,window.mean()*.02)
        goal = _db(window+floor)
        def losses(x):
            err = abs(_db(bed+x+floor)-goal)
            return err.mean(-1)@weights
        lib = library[:,:end]
        costs = losses(lib)
        # Limit within-class aliases. Compare joint hypotheses even if the
        # strongest single is neither member of the best pair.
        shortlist = []
        for f in sorted(set(names)):
            idx = np.flatnonzero(names==f)
            shortlist.extend(idx[np.argsort(costs[idx])[:4]])
        orig = [nearest(n,v) for u,n,v in old]
        before = float(losses(sum((templates[k][:end] for k in orig),np.zeros_like(bed))))
        best,chosen = before,orig
        old_types = {families[n] for _,n,v in old}
        pair = set(o.get('possible_pair',[])) if o else set()
        choices = [(j,) for j in shortlist]
        if len(old)==2 or pair:
            choices += [(j,k) for j in shortlist for k in shortlist if j<k
                        and names[j]!=names[k] and not (names[j].endswith('hat') and names[k].endswith('hat'))
                        and (len(old)==2 or {names[j],names[k]}==pair)]
        eligible = []
        for option in choices:
            types = {names[j] for j in option}
            if not old and not types.intersection(prior):
                continue
            if len(old)>len(option) and (pair or not o or not o.get('confident')):
                continue
            if not types.issubset(old_types|prior|pair) and old:
                continue
            eligible.append(option)
        if eligible:
            values = losses(np.stack([sum(lib[j] for j in option) for option in eligible]))
            for option,value in zip(eligible,values):
                types = {names[j] for j in option}
                penalty = .15+.25*len(types-old_types)+.45*abs(len(old)-len(option))
                penalty += .18*len(prior-types)
                if old:
                    penalty += .35*sum(keys[j][0] not in favorites and keys[j][0] not in
                                        [n for _,n,v in old] for j in option)
                if favorites and not any(keys[j][0] in favorites for j in option):
                    penalty += .25
                if value+penalty<best:
                    best,chosen = value+penalty,[keys[j] for j in option]
        new = old
        if chosen!=orig and before-best>(.60 if not old else .55):
            pool = list(old)
            new = []
            for n,v in sorted(chosen,key=lambda k:families[k[0]] not in old_types):
                match = next((row for row in pool if families[row[1]]==families[n]),None)
                if match:
                    pool.remove(match)
                if not match and pool:
                    match = pool.pop(0)
                new.append((match[0] if match else t,n,v))
            log.append(dict(ms=t,old=old,new=new,peers=len(peers),improvement=float(before-best)))
        result.extend(new)
        for u,n,v in new:
            place(u,nearest(n,v))
    return sorted(result),log


def compare(source, versions):
    """Stereo band errors on active source frames. Lower is closer."""
    validate(source,[])
    ref = bands(frames(source))
    mask = _db(ref.mean(1))>-64
    report = {}
    for name,x in versions.items():
        validate(x,[])
        if x.shape!=source.shape:
            raise ValueError('Unaligned render')
        diff = abs(_db(ref+1e-10)-_db(bands(frames(x))+1e-10))
        report[name] = float(diff[mask].mean()) if mask.any() else None
    return report


def retain(source,hybrid,control,trial,events,changes):
    """Gate edits on the host's actual bounce, including neighboring tails."""
    from scipy.signal import butter,sosfilt
    def measure(x):
        validate(x,[])
        if x.shape!=source.shape:
            raise ValueError('Unaligned audio')
        parts = []
        for band in [(350,2000),(2800,7500),(7500,16000)]:
            y = sosfilt(butter(3,band,fs=48000,btype='bandpass',output='sos'),x,axis=0)
            parts.append(_db(np.mean(y[:len(y)//1200*1200].reshape(-1,1200,2)**2,axis=1)+1e-8))
        return np.stack(parts,axis=1)
    x,h,a,b = map(measure,(source,hybrid,control,trial))
    def error(ref):
        return (abs(ref-a)-abs(ref-b)).mean(-1)
    improvement = .8*error(x)+.2*error(h)
    rows = set(map(tuple,events))
    decisions = []
    for r in changes:
        i = r['ms']//25
        early = improvement[i:i+7,1:].mean()
        late = improvement[i+7:i+22,1:].mean() if i+7<len(x) else early
        body = improvement[i:i+12,0].mean()
        original = (abs(x[i:i+10,1:]-a[i:i+10,1:])-abs(x[i:i+10,1:]-b[i:i+10,1:])).mean()
        margin = .65 if len(r['old'])!=len(r['new']) else .22
        keep = original>margin and early>0 and late>-.6 and body>-.9 and .7*early+.3*late>margin
        if keep:
            rows.difference_update(map(tuple,r['old']))
            rows.update(map(tuple,r['new']))
        decisions.append(dict(ms=r['ms'],keep=bool(keep),attack=float(early),tail=float(late)))
    if len({(t,n) for t,n,v in rows})!=len(rows):
        raise ValueError('Duplicate note after validation')
    return sorted(rows),decisions


def hidden_voice(target,known,library,keys,families):
    """Fit a missing voice conditional on an existing, trusted instrument."""
    n,v = known
    base = library[keys.index(min((k for k in keys if k[0]==n),key=lambda k:abs(k[1]-v)))]
    eligible = [j for j,(m,_) in enumerate(keys) if families[m]!=families[n]
                and not (families[m].endswith('hat') and families[n].endswith('hat'))]
    if not eligible:
        return None
    floor = max(1e-10,target.mean()*.01)
    def cost(p):
        return np.mean(abs(_db(target+floor)-_db(p+floor)),axis=(-1,-2))
    single = min(cost(base*g) for g in (.5,1.,2.,3.))
    joint = np.minimum.reduce([cost(g*base+library[eligible]) for g in (.5,1.,2.)])
    j = int(joint.argmin())
    if single-joint[j]>.95 and joint[j]<3.:
        return keys[eligible[j]]


def audit_pairs(source,events,observations,bank,gain=1.):
    """Advisory only. Estimate the second voice after subtracting known shells."""
    families = {n:g for (n,v),(g,p,x) in bank.items()}
    keys = [k for k in bank if families[k[0]]!='shell']
    length = 17280
    power = {k:bands(frames(x[:length]))*gain**2 for k,(_,_,x) in bank.items()}
    lib = np.stack([power[k] for k in keys])
    prompts = []
    for o in observations:
        if not o.get('possible_pair'):
            continue
        t = o['ms']
        nearby = [(u,n,v) for u,n,v in events if abs(t-u)<=25 and n in families]
        metal = [(u,n,v) for u,n,v in nearby if n not in SHELL]
        if len(metal)!=1:
            continue
        u,n,v = metal[0]
        if u*48+length>len(source):
            continue
        end = min([j-u for j,b,z in events if j>u+30]+[360])//20
        if end<6:
            continue
        p = bands(frames(source[u*48:u*48+length]))[:end]
        for j,b,z in nearby:
            if b in SHELL:
                k = min((k for k in bank if k[0]==b),key=lambda k:abs(k[1]-z))
                p = np.maximum(0,p-power[k][:end])
        suggested = hidden_voice(p,(n,v),lib[:,:end],keys,families)
        if suggested:
            other = families[suggested[0]]
            prompts.append(dict(ms=u,note=n,partner=suggested[0],family=other,
                                agreement=sorted([families[n],other])==o['possible_pair']))
    return prompts
