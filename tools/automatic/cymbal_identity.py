"""Identity-first selection on aligned stereo 48 kHz performances."""
import numpy as np
from .cymbal_context import SHELL
from .cymbal_decay import profile, envelope, _db
from .cymbal_audit import _aligned, apply, verify


def signature(p):
    """Normalized tone and decay, excluding the first 30 ms of shell attack."""
    colour = _db(p[...,3:18,:,:2].mean((-1,-3)))
    level = envelope(p)[...,3:18].reshape(*colour.shape[:-1],3,5).mean(-1)
    return np.concatenate([a-a.mean(-1,keepdims=True) for a in (colour,level)],-1)


def residual(x,shell):
    p = profile(x)
    return np.maximum(p-profile(shell),.1*p)


def select(source,base,shell,rows,bank,protected=()):
    _aligned(rows,source,base,shell)
    keys = [k for k in bank if k[0] not in SHELL and bank[k][0]!='shell']
    if not keys or min(len(bank[k][2]) for k in keys)<8640:
        raise ValueError('Need isolated 180 ms cymbal samples')
    labels = {n:bank[n,v][0] for n,v in keys}
    samples = np.stack([profile(bank[k][2][:8640]) for k in keys])
    kit = signature(samples)
    metals = sorted((t,n,v) for t,n,v in rows if n not in SHELL)
    observations = []
    for i,(t,n,v) in enumerate(metals):
        if (n not in labels or t<100 or (t+460)*48>len(source)
                or any(abs(u-t)<650 for u in protected)
                or (i and t-metals[i-1][0]<90)
                or (i+1<len(metals) and metals[i+1][0]-t<180)):
            continue
        sl = slice(t*48,(t+180)*48)
        target = residual(source[sl],shell[sl])
        if envelope(target)[3:10].mean()<-58:
            continue
        ref = signature(target)
        current = signature(residual(base[sl],shell[sl]))
        observations.append((t,n,v,ref,current))
    proposals = []
    for t,n,v,ref,current in observations:
        distance = np.mean(abs(current-ref))
        if distance<1.6:
            continue
        peers = [labels[b] for u,b,_,f,_ in observations if 0<abs(u-t)<1650
                 and np.mean(abs(f-ref))<2.1]
        loss = np.mean(abs(kit-ref),axis=1)
        support = np.array([peers.count(labels[b])/max(3,len(peers)) for b,_ in keys])
        score = loss-.4*support
        j = int(score.argmin())
        b,z = keys[j]
        own = min(loss[l] for l,key in enumerate(keys) if key[0]==n)
        if b==n or own-loss[j]<.5 or loss[j]>2.0 or distance-loss[j]<.8:
            continue
        if labels[b]!=labels[n]:
            # A change in family needs local agreement or a clear acoustic lead.
            rival = min(loss[l] for l,(h,_) in enumerate(keys) if labels[h]!=labels[b])
            if support[j]<.5 and rival-loss[j]<.45:
                continue
            if labels[n].endswith('hat') and labels[b]=='open hat' and ref[-3]-ref[-1]>4:
                continue
        proposals.append(dict(ms=t,old=(t,n,v),new=(t,b,z),kind='identity',
                              prior=labels[n],voice=labels[b],peers=len(peers),
                              support=float(support[j]),before=float(distance),fit=float(loss[j])))
    chosen = []
    for r in sorted(proposals,key=lambda a:a['fit']-a['before']):
        if all(abs(r['ms']-s['ms'])>=900 for s in chosen):
            chosen.append(r)
    return sorted(chosen,key=lambda a:a['ms'])


def identity_gain(source,base,test,shell,t):
    sl = slice(t*48,(t+180)*48)
    ref,a,b = [signature(residual(y[sl],shell[sl])) for y in (source,base,test)]
    delta = abs(a-ref)-abs(b-ref)
    return float(delta.mean()),float(delta[:6].mean()),float(delta[6:].mean())


def finish_hit(source,render,shell):
    """Bounded production pass on a selected hit. Never change the MIDI here."""
    from scipy.ndimage import gaussian_filter1d
    from .cymbal_transfer import _bands, _apply
    from .cymbal_audit import _level_error
    metal = render-shell
    x,b,y = map(_bands,(source,shell,metal))
    target = np.maximum(x-b,.08*x)
    # Estimate tone independently of absolute volume and kick transients.
    diff = _db(target[2:10].mean((0,2)))-_db(y[2:10].mean((0,2)))
    eq = np.clip(gaussian_filter1d(diff-diff.mean(),1)*.8,-4,4)
    window = np.interp(np.arange(len(y)),[0,2,10,15],[0,1,1,0])
    curve = window[:,None,None]*eq[None,:,None]*np.ones(2)
    filtered = _apply(metal,curve)
    level = lambda a: _db(a.sum(1).mean(1))
    delta = level(target)-level(_bands(filtered))
    confidence = np.clip(1-b.sum((1,2))/(x.sum((1,2))+1e-10),0,1)
    trim = gaussian_filter1d(np.clip(delta,-9,4)*confidence,.75)*window
    amp = np.interp(np.arange(len(render)),np.arange(len(trim))*960+480,trim)
    candidate = shell+filtered*10**(amp[:,None]/20)
    candidate[:960] = render[:960]
    candidate[16*960:] = render[16*960:]
    if np.max(abs(candidate))<1 and _level_error(source,render,candidate)>0:
        return candidate
    return render


def decide(source,base,shell,rows,edits,trial,bank,previous=None,protected=()):
    """Keep the M26 waveform outside isolated, verified performance edits."""
    checked,_,report = verify(source,base,trial,rows,edits)
    result = base.copy()
    kept = []

    def accept(r,audio):
        t = r['ms']
        sl = slice((t-20)*48,(t+440)*48)
        result[sl] = audio[sl]
        kept.append(r)

    for r in report:
        gain,tone,decay = identity_gain(source,base,checked,shell,r['ms'])
        consensus = r['prior']==r['voice'] or (r['peers']>=2 and r['support']>=.5)
        ok = r['accepted'] and consensus and gain>.35 and tone>.15 and decay>-.75
        r.update(accepted=bool(ok),shape_gain=gain,tone_gain=tone,decay_gain=decay)
        if ok:
            t = r['ms']
            sl = slice(t*48,(t+180)*48)
            def full_error(audio):
                return np.mean(abs(signature(profile(audio[sl]))-signature(profile(source[sl]))))
            if full_error(checked)>=full_error(base):
                r.update(accepted=False)
                continue
            accept(r,checked)
            region = slice((t-20)*48,(t+440)*48)
            result[region] = finish_hit(source[region],checked[region],shell[region])
            if full_error(result)>full_error(checked):
                result[region] = checked[region]
    if previous is not None:
        audio,history = previous
        _aligned(rows,base,audio)
        # Reuse an audited M27 variant only within the same articulation.
        # A family change must pass the new cross-family comparison.
        for item in history:
            if not item['accepted'] or item['kind'] not in ('voice','accent'):
                continue
            t = item['ms']
            if t<100 or (t+440)*48>len(base) or any(abs(t-r['ms'])<900 for r in kept):
                continue
            if any(abs(u-t)<650 for u in protected):
                continue
            if item['old'][0]!=t or item['new'][0]!=t:
                raise ValueError('Previous edit must preserve timing')
            _,n,_ = item['old']
            _,b,_ = item['new']
            labels = {key[0]:val[0] for key,val in bank.items()}
            if n in SHELL or b in SHELL or n not in labels or labels[n]!=labels.get(b):
                continue
            gain,tone,decay = identity_gain(source,base,audio,shell,t)
            ok = gain>.15 and min(tone,decay)>-.2
            r = dict(item,accepted=bool(ok),shape_gain=gain,tone_gain=tone,
                     decay_gain=decay,previous=True)
            report.append(r)
            if ok:
                accept(r,audio)
    final = apply(rows,kept)
    _aligned(final,result)
    return result,final,report
