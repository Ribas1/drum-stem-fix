"""M31. Song-local acoustic evidence and temporal context for cymbal events."""
from collections import Counter
import numpy as np
from scipy.special import softmax,expit
from .cymbal_identity import signature, residual, _aligned, SHELL
from .cymbal_decay import profile, envelope, _db


def evidence(features,classes,times):
    """Leave the query and adjacent strikes out of the song model."""
    names = sorted(set(classes))
    votes = np.eye(len(names))[[names.index(g) for g in classes]]
    result = []
    for t,f in zip(times,features):
        distance = np.mean(abs(features-f),axis=1)
        weights = np.exp(-.5*(distance/1.1)**2)*(abs(times-t)>1200)
        if not weights.any():
            result.append(np.full(len(names),1/len(names)))
            continue
        counts = (weights@votes+.2)/(votes.sum(0)+4)*len(times)/len(names)
        result.append((counts+.15)/(counts.sum()+.15*len(names)))
    return names,np.asarray(result)


def neighbors(times,i):
    """Search the real event timeline in both directions, including run edges."""
    t = times[i]
    best,quality = [],0.
    for step in abs(times-t):
        if not 170<=step<=1400:
            continue
        peers,score = [],0.
        for direction in (-1,1):
            for beat in range(1,6):
                expected = t+direction*step*beat
                pos = np.searchsorted(times,expected)
                j = min(range(max(0,pos-1),min(len(times),pos+1)),key=lambda k:abs(times[k]-expected))
                offset = abs(times[j]-expected)/max(20,step*.06)
                if offset>1:
                    break
                score += (1-.4*offset)/beat**.25
                peers.append(j)
        if score>quality:
            best,quality = peers,score
    return best


def infer(source,shell,rows,labels,protected=()):
    _aligned(rows,source,shell)
    groups = {}
    for t,n,v in sorted(rows):
        if n in SHELL or n not in labels:
            continue
        if not groups or t-start>=32:
            start = t
            groups[t] = []
        groups[start].append((t,n,v))
    times = np.array([t for t in groups if t>=100 and (t+450)*48<=len(source)])
    if len(times)<2:
        return []
    features,classes,rises = [],[],[]
    for t in times:
        sl = slice(t*48,(t+180)*48)
        power = residual(source[sl],shell[sl])
        level = envelope(power)
        prior = envelope(profile(source[(t-70)*48:(t-10)*48]))
        rise = np.mean(level[2:9])-np.median(prior)
        rises.append(rise)
        features.append(np.r_[signature(power),level[3:15].mean(),np.clip(rise,-6,12)*.5])
        classes.append(labels[groups[t][0][1]] if len(groups[t])==1 else 'layer')
    features = np.stack(features)
    names,model = evidence(features,classes,times)
    report = []
    for i,t in enumerate(times):
        local = neighbors(times,i)
        rhythm = np.zeros(len(names))
        for j in local:
            similarity = np.mean(abs(features[j]-features[i]))
            rhythm[names.index(classes[j])] += np.exp(-.5*(similarity/2.5)**2)
        # A coherent run on either side is stronger evidence than scattered votes.
        for side in (-1,1):
            ordered = sorted((j for j in local if (j-i)*side>0),key=lambda j:abs(j-i))
            if len(ordered)<3:
                continue
            head = ordered[0]
            streak = []
            for j in ordered:
                if classes[j]!=classes[head] or classes[j]=='layer':
                    break
                streak.append(j)
            if len(streak)>=3:
                d = np.mean(abs(features[i]-np.median(features[streak],axis=0)))
                rhythm[names.index(classes[head])] += .9*len(streak)*np.exp(-.5*(d/1.6)**2)
        logits = np.log(model[i])+.85*rhythm
        logits[names.index(classes[i])] += .9
        probs = softmax(logits)
        winner = names[int(probs.argmax())]
        peers = [j for j in local if classes[j]==winner]
        old = groups[t]
        new = None
        confidence = float(probs.max())
        if (len(old)==1 and winner!=classes[i] and winner!='layer' and len(peers)>=2
                and confidence>.62 and expit((rises[i]+1)/2)>.4
                and not any(abs(t-u)<650 for u in protected)
                and (not i or t-times[i-1]>=170)
                and (i+1==len(times) or times[i+1]-t>=185)):
            note = Counter(groups[times[j]][0][1] for j in peers).most_common(1)[0][0]
            new = (int(t),note,old[0][2])
        report.append(dict(ms=int(t),old=old[0],new=new,prior=classes[i],winner=winner,
                           confidence=confidence,rise=float(rises[i]),neighbors=[int(times[j]) for j in local],
                           acoustic=dict(zip(names,model[i].tolist()))))
    return report


def revise(rows,report):
    edits = {tuple(r['old']):tuple(r['new']) for r in report if r['new']}
    return sorted(edits.get(tuple(r),tuple(r)) for r in rows)


def score(source,render):
    """Separate level from normalized timbre and decay."""
    ref,actual = map(profile,(source,render))
    shape = np.mean(abs(signature(ref)-signature(actual)))
    level = np.mean(abs(envelope(ref)-envelope(actual)))
    return np.array([shape,level])


def regression(source,base,result,cases):
    """A case specifies a reviewed time range and permissible mean error change."""
    checks = []
    for case in cases:
        start,end = case['start'],case['end']
        if start<0 or end*48>len(source) or end-start<180:
            raise ValueError('Invalid listening interval')
        sl = slice(start*48,end*48)
        changes = []
        for i in sorted(set(range(start,end-179,90)) | {end-180}):
            part = slice(i*48,(i+180)*48)
            changes.append(score(source[part],result[part])-score(source[part],base[part]))
        delta = np.stack(changes)
        checks.append(dict(name=case['name'],unchanged=np.array_equal(base[sl],result[sl]),
                           worst=delta.max(0).tolist(),passed=bool(delta.max()<=case.get('tolerance',.25))))
    return checks


def review(source,base,shell,trial,rows,report,cases=()):
    from .cymbal_identity import finish_hit
    from .cymbal_audit import _level_error
    _aligned(rows,source,base,shell,trial)
    result = base.copy()
    accepted,log = [],[]
    for i,r in enumerate(report):
        if not r['new']:
            continue
        t = r['ms']
        length = min(360,report[i+1]['ms']-t-5) if i+1<len(report) else 360
        region = slice((t-20)*48,(t+440)*48)
        sl = slice((t-5)*48,(t+length)*48)
        a = base[sl]
        window = np.interp(np.arange(len(a)),[0,240,len(a)*.76,len(a)-1],[0,1,1,0])[:,None]
        def metrics(y):
            return score(source[sl][240:8880],y[240:8880])
        initial = metrics(a)
        options = {}
        for tag,audio in [('production',base),('instrument',trial)]:
            shaped = finish_hit(source[region],audio[region],shell[region])
            b = a+window*(shaped[720:720+len(a)]-a)
            tone,level = initial-metrics(b)
            band = _level_error(source[sl],a,b)
            value = .6*tone+.25*level+.15*band
            if tone>.12 and level>-.25 and band>-.15 and np.max(abs(b))<1:
                options[tag] = (float(value),b)
        control = options.get('production',(0,None))[0]
        decision = 'keep'
        if options.get('instrument',(0,None))[0]>max(.14,control+.08):
            decision = 'instrument'
        elif control>.15:
            decision = 'production'
        if decision!='keep':
            result[sl] = options[decision][1]
            touched = [c for c in cases if c['start']<t+length and c['end']>t-5]
            if any(not q['passed'] for q in regression(source,base,result,touched)):
                result[sl] = a
                decision = 'regression'
            elif decision=='instrument':
                accepted.append(r)
        log.append(dict(ms=t,decision=decision,end=t+length,
                        scores={k:v[0] for k,v in options.items()}))
    final = revise(rows,accepted)
    _aligned(final,result)
    return result,final,log,regression(source,base,result,cases)
