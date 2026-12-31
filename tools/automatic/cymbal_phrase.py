"""Joint cymbal voice paths for rhythmic phrases. Stereo 48 kHz, integer ms."""
from collections import Counter
import numpy as np
from .cymbal_pulse import update
from .cymbal_identity import signature, profile, envelope, SHELL, _aligned


def path(features,voices):
    """Minimum-cost sequence with acoustic change-dependent transition costs."""
    names = sorted(set(voices))
    centers = np.stack([np.median(features[np.array(voices)==n],axis=0) for n in names])
    loss = np.mean(abs(features[:,None]-centers),axis=2)
    loss += .45*(np.array(voices)[:,None]!=names)
    prior = 1/np.sqrt([voices.count(n) for n in names])
    cost = loss[0]+prior
    parents = []
    for i in range(1,len(features)):
        change = np.mean(abs(features[i]-features[i-1]))
        penalty = 3.8*np.exp(-.5*(change/1.5)**2)
        options = cost[:,None]+penalty*(1-np.eye(len(names)))
        parents.append(options.argmin(0))
        cost = options.min(0)+loss[i]+prior
    j = int(cost.argmin())
    result = [names[j]]
    for parent in reversed(parents):
        j = int(parent[j])
        result.append(names[j])
    return result[::-1]


def phrases(times):
    """Trace every local pulse, including interleaved subdivisions."""
    grid = np.array(times)
    found = set()
    for i,t in enumerate(times):
        for u in times[i+1:i+5]:
            if not 170<=u-t<=1400:
                continue
            seq = [t,u]
            while True:
                period = np.median(np.diff(seq[-6:]))
                expected = seq[-1]+period
                j = np.searchsorted(grid,expected)
                v = min(times[j-1:j+1],key=lambda z:abs(z-expected))
                if abs(v-expected)>max(18,.05*period):
                    break
                seq.append(v)
            if len(seq)>=4:
                found.add(tuple(seq))
    # Prefer the nearest pulse when two hypotheses cover the same strikes.
    used = set()
    for chain in sorted(found,key=lambda a:((a[-1]-a[0])/(len(a)-1)//50,-len(a),a)):
        segment = []
        for t in (*chain,None):
            if t is None or t in used:
                if len(segment)>=4:
                    used.update(segment)
                    yield segment
                segment = []
            else:
                segment.append(t)


def plan(source,rows,labels,protected=()):
    _aligned(rows,source)
    groups = {}
    for t,n,v in sorted(rows):
        if n in SHELL:
            continue
        if not groups or t-start>=32:
            start = t
            groups[t] = []
        groups[start].append((t,n,v))
    times = sorted(groups)
    index = {t:i for i,t in enumerate(times)}
    report = []
    for chain in phrases(times):
        # A subdivision boundary or protected passage starts a separate phrase.
        sections = []
        for t in chain:
            if (t<350 or (t+500)*48>=len(source) or any(abs(t-u)<650 for u in protected)
                    or any(n not in labels for _,n,_ in groups[t])):
                sections.append([])
                continue
            if not sections or (sections[-1] and index[t]-index[sections[-1][-1]]!=index[chain[1]]-index[chain[0]]):
                sections.append([])
            sections[-1].append(t)
        for ticks in sections:
            if len(ticks)<4:
                continue
            main = [max(groups[t],key=lambda r:(not labels[r[1]].endswith('hat'),r[2])) for t in ticks]
            voices = [n for _,n,_ in main]
            feats = []
            for t in ticks:
                p = profile(source[t*48:(t+180)*48])
                feats.append(np.r_[signature(p),envelope(p)[3:].mean()])
            selected = path(np.stack(feats),voices)
            counts = Counter(voices)
            old,new = [],[]
            for t,chosen,orig in zip(ticks,selected,main):
                if counts[chosen]<3 or (labels[chosen]==labels[orig[1]] and len(groups[t])==1):
                    continue
                group = groups[t]
                # Only consolidate a layer when single strikes establish the voice.
                same = [u for u in ticks if len(groups[u])==1 and groups[u][0][1]==chosen]
                if len(group)>1 and (len(same)<len(ticks)/2 or
                        not all(n==chosen or labels[n].endswith('hat') for _,n,_ in group)):
                    continue
                if len(group)==1 and chosen==orig[1]:
                    continue
                old.extend(group)
                new.append((t,chosen,orig[2]))
            report.append(dict(times=ticks,voices=voices,old=old,new=new))
    return sorted(report,key=lambda r:r['times'][0])


def costs(source,render,times,voices):
    """Measure absolute sound, transitions and unsupported changes together."""
    def describe(audio):
        p = np.stack([profile(audio[t*48:(t+180)*48]) for t in times])
        return signature(p),envelope(p)
    ref,level = describe(source)
    shape,actual = describe(render)
    delta = shape-ref
    sound = float(np.mean(abs(delta)))
    transition = float(np.mean(abs(np.diff(delta,axis=0))))
    volume = float(np.mean(abs(actual-level)))
    similarity = np.exp(-.5*(np.mean(abs(np.diff(ref,axis=0)),axis=1)/1.6)**2)
    switches = float(np.mean(similarity*(np.diff(voices)!=0)))
    total = .45*sound+.35*transition+.2*volume+2.5*switches
    return dict(sound=sound,transition=transition,volume=volume,switches=switches,total=total)


def review(source,base,shell,trial,rows,groups,cases=()):
    from .cymbal_continuity import regression
    from .cymbal_identity import finish_hit
    from .cymbal_pulse import shape
    _aligned(rows,source,base,shell,trial)
    result = base.copy()
    kept,log = [],[]
    timeline = sorted({t for t,n,_ in rows if n not in SHELL})
    for group in groups:
        if not group['new']:
            continue
        ticks = group['times']
        before = group['voices']
        mapping = {t:n for t,n,_ in group['new']}
        after = [mapping.get(t,n) for t,n in zip(ticks,before)]
        candidate = result.copy()
        windows = []
        for t in sorted(mapping):
            stop = min(t+400,next((u-5 for u in timeline if u>=t+32),t+400))
            if stop-t<180:
                break
            region = slice((t-20)*48,(t+440)*48)
            sl = slice((t-5)*48,stop*48)
            window = np.interp(np.arange(stop-t+5)*48,[0,240,(stop-t)*36,(stop-t+4)*48],[0,1,1,0])
            weight = np.repeat(window,48)[:,None]
            raw = trial[region]
            fitted = finish_hit(source[region],raw,shell[region])
            extended = slice((t-100)*48,(t+440)*48)
            fitted = np.concatenate((trial[(t-100)*48:(t-20)*48],fitted))
            shaped = shape(source[extended],fitted,shell[extended],[100])[3840:]
            candidate[sl] += weight*(shaped[720:720+len(weight)]-candidate[sl])
            windows.append((t-5,stop))
        if len(windows)!=len(mapping):
            log.append(dict(times=ticks,decision='dense'))
            continue
        old = costs(source,result,ticks,before)
        new = costs(source,candidate,ticks,after)
        # A lower switch count alone cannot justify rewriting the phrase.
        acoustic = lambda q: .45*q['sound']+.35*q['transition']+.2*q['volume']
        ok = (acoustic(new)<acoustic(old) and new['total']<old['total']-.025 and new['volume']<old['volume']+.3
              and new['sound']<old['sound']+.3 and new['transition']<old['transition']+.35
              and all(np.max(abs(candidate[l*48:u*48]))<1 for l,u in windows))
        if ok:
            touched = [c for c in cases if any(c['start']<u and c['end']>l for l,u in windows)]
            ok = all(c['passed'] for c in regression(source,base,candidate,touched))
        if ok:
            result = candidate
            kept.append(group)
        log.append(dict(times=ticks,windows=windows,before=old,after=new,
                        decision='phrase' if ok else 'keep'))
    final = update(rows,kept)
    _aligned(final,result)
    return result,final,log,regression(source,base,result,cases)
