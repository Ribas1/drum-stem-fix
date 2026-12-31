"""Sequence-aware review of an aligned 48 kHz stereo performance."""
import numpy as np
from .cymbal_identity import signature, residual, finish_hit, SHELL, _aligned, apply
from .cymbal_decay import profile, envelope
from .cymbal_audit import _level_error


def family(label):
    return 'hat' if label.endswith('hat') else label


def plan(source,base,shell,rows,bank,protected=()):
    _aligned(rows,source,base,shell)
    labels = {n:g for (n,v),(g,_,_) in bank.items() if n not in SHELL and g!='shell'}
    hits = sorted((t,n,v) for t,n,v in rows if n not in SHELL)
    obs = []
    for i,(t,n,v) in enumerate(hits):
        gap = hits[i+1][0]-t if i+1<len(hits) else 500
        if (gap<190 or (i and t-hits[i-1][0]<95) or n not in labels
                or t<100 or (t+500)*48>len(base) or any(abs(u-t)<650 for u in protected)):
            continue
        sl = slice(t*48,(t+180)*48)
        x = residual(source[sl],shell[sl])
        if envelope(x)[3:12].mean()<-59:
            continue
        f = signature(x)
        g = signature(residual(base[sl],shell[sl]))
        obs.append((t,n,v,f,g,min(gap-5,400)))
    if not obs:
        return []
    ref = np.stack([r[3] for r in obs])
    times = np.array([r[0] for r in obs])
    errors = abs(ref-np.stack([r[4] for r in obs])).mean(1)
    result = []
    for i,(t,n,v,f,g,length) in enumerate(obs):
        if errors[i]<1.25:
            continue
        dist = abs(ref-f).mean(1)
        # Compare adjacent changes in colour and decay with recurring phrases.
        local = np.flatnonzero((abs(times-t)<=2400)&(times!=t))
        if not len(local):
            continue
        similar = [j for j in np.argsort(dist)[:24] if j!=i and dist[j]<1.5
                   and family(labels[obs[j][1]])==family(labels[n])]
        peers = [j for j in similar if errors[j]+.35<errors[i]
                 and abs((ref[j,-3]-ref[j,-1])-(f[-3]-f[-1]))<3]
        new = n
        if peers:
            j = min(peers,key=lambda h:dist[h]+.5*errors[h]+.4*(abs(times[h]-t)>2400))
            b = obs[j][1]
            votes = sum(obs[h][1]==b for h in peers)
            if (dist[j]<1.1 and (abs(times[j]-t)<=2400 or votes>=2)
                    and (labels[b]==labels[n] or (votes>=2 and dist[j]<.8))
                    and np.mean(abs(obs[j][4]-f))+.3<errors[i]):
                new = b
        result.append(dict(ms=t,old=(t,n,v),new=(t,new,v),length=length,
                           peers=len(peers),neighbors=len(local),error=float(errors[i])))
    return result


def review(source,base,shell,trial,rows,edits):
    """Compare transition errors with both neighbors and an EQ-only control."""
    _aligned(rows,source,base,shell,trial)
    result = base.copy()
    report,changes = [],[]
    times = sorted({t for t,n,_ in rows if n not in SHELL and (t+180)*48<=len(base)})
    def difference(audio,t):
        sl = slice(t*48,(t+180)*48)
        return signature(profile(audio[sl]))-signature(profile(source[sl]))
    for edit in edits:
        t = edit['ms']
        i = times.index(t)
        near = [times[j] for j in (i-1,i+1) if 0<=j<len(times) and abs(times[j]-t)<2500]
        if not near:
            continue
        neighbors = np.stack([difference(result,u) for u in near])
        sl = slice((t-5)*48,(t+edit['length'])*48)
        region = slice((t-20)*48,(t+440)*48)
        a = base[sl]
        window = np.interp(np.arange(len(a)),[0,240,len(a)*.78,len(a)-1],[0,1,1,0])[:,None]
        target = signature(profile(source[sl][240:8880]))
        def metrics(y):
            delta = signature(profile(y[240:8880]))-target
            return np.mean(abs(delta)),np.mean(abs(neighbors-delta),axis=1)
        err,transition = metrics(a)
        best,kind,choice = 0.,'keep',a
        for tag,audio in [('production',base),('instrument',trial)]:
            if tag=='instrument' and tuple(edit['old'])==tuple(edit['new']):
                continue
            shaped = finish_hit(source[region],audio[region],shell[region])
            y = a+window*(shaped[720:720+len(a)]-a)
            if np.max(abs(y))>=1:
                continue
            cost,context = metrics(y)
            gain = err-cost
            benefit = transition-context
            level = _level_error(source[sl],a,y)
            if gain<.25 or min(benefit)<-.1 or level<.05:
                continue
            score = gain+.5*benefit.mean()+.15*level
            if score>best+(.2 if tag=='instrument' else 0):
                best,kind,choice = score,tag,y
        result[sl] = choice
        if kind=='instrument':
            changes.append(edit)
        report.append(dict(edit,kind=kind,score=float(best)))
    final = apply(rows,changes)
    _aligned(final,result)
    return result,final,report
