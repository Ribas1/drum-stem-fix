"""Source-conditioned selection and post-render processing of isolated cymbals."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .cymbal_context import SHELL
from .recovery import validate


def db(x):
    return 10*np.log10(x+1e-12)


def spectrum(x):
    blocks = x[:len(x)//960*960].reshape(-1,960,2)
    f = np.fft.rfft(blocks*np.hanning(960)[None,:,None],axis=1)
    return abs(f[:,60:320])**2/172800


def _describe(p):
    level = db(p[...,20:,:].sum(-2).mean(-1))
    mean = p.mean(-3).mean(-1)
    colour = db(mean.reshape(*mean.shape[:-1],13,20).sum(-1))
    colour -= colour.mean(-1,keepdims=True)
    spec = db(mean)
    ring = gaussian_filter1d(spec,1,axis=-1)-gaussian_filter1d(spec,5,axis=-1)
    return level,colour,ring


def fingerprint(x):
    """Fixed-duration signature for comparisons with labelled source hits."""
    p = spectrum(x[:7680])
    if len(p)<8:
        raise ValueError('Need 160 ms of audio')
    level,tone,detail = _describe(p)
    pan = db(p.mean((0,1)))
    return np.r_[tone, .6*(level-level.mean()), pan-pan.mean(),.7*detail.reshape(13,20).mean(1)]


def learn(samples):
    """Keep labelled examples separate so a single match cannot dictate a note."""
    return [(n,v,fingerprint(x)) for n,v,x in samples]


def identify(source,shell,events,bank,protected=(),examples=()):
    """Compare cross-family alternatives over a hit and its acoustic peers."""
    validate(source,events)
    validate(shell,events)
    if source.shape!=shell.shape:
        raise ValueError('Unaligned shell')
    keys = [k for k,(g,_,x) in bank.items() if g!='shell' and len(x)>=28800]
    if not keys:
        raise ValueError('Need isolated 600 ms cymbal samples')
    labels = [bank[k][0] for k in keys]
    kit = np.stack([spectrum(bank[k][2][:28800]) for k in keys])
    metals = sorted((t,n,v) for t,n,v in events if n not in SHELL)
    cache,obs = {},[]
    for t,n,v in metals:
        if any(abs(u-t)<350 for u in protected):
            continue
        peers = [(j,b) for j,b,z in metals if abs(j-t)<28]
        if len(peers)>1 and any(k[0]==n and bank[k][0].endswith('hat') for k in keys):
            continue
        end = next((j for j,b,z in metals if j>t+32),t+600)
        i = t*48
        size = min(30,(end-t)//20,(len(source)-i)//960)
        if size<7:
            continue
        view = slice(i,i+size*960)
        raw = spectrum(source[view])
        bed = spectrum(shell[view])
        # Do not let a coincident shell determine the resonance profile.
        p = np.maximum(raw-bed,.15*raw)
        if len(peers)>1:
            p[:2] *= .55
        level,colour,ring = _describe(p)
        if level[:4].mean()<-60:
            continue
        if size not in cache:
            cache[size] = _describe(kit[:,:size])
        env,tone,detail = cache[size]
        gain = np.clip(db(p[2:].mean())-db(kit[:,2:size].mean((1,2,3))),-12,12)
        diff = env-level+gain[:,None]
        attack = np.mean(abs(diff[:,:4]),1)
        tail = np.mean(abs(diff[:,4:]-diff[:,:4].mean(1,keepdims=True)),1)
        error = .30*attack+.30*tail+.25*np.mean(abs(tone-colour),1)+.15*np.mean(abs(detail-ring),1)
        shape = np.r_[colour,level[3:7].mean()-level[:3].mean(),level[-3:].mean()-level[:3].mean()]
        obs.append((t,n,v,size,shape,error,gain,len(peers)>1))
    changes,report = {},[]
    for t,n,v,size,shape,err,gain,paired in obs:
        near = sorted([(np.mean(abs(shape-s)),u) for u,_,_,l,s,_,_,_ in obs
                       if abs(u-t)>350 and abs(size-l)<=5 and np.mean(abs(shape-s))<2.1])[:8]
        times = {u for _,u in near}
        scores = err
        if len(times)>=2:
            scores = .55*err+.45*np.median([e for u,_,_,_,_,e,_,_ in obs if u in times],axis=0)
        own = [j for j,k in enumerate(keys) if k[0]==n]
        if not own:
            continue
        if paired:
            scores = scores.copy()
            scores[[g.endswith('hat') for g in labels]] = np.inf
        j = int(scores.argmin())
        b,z = keys[j]
        margin = float(min(scores[own])-scores[j])
        current = labels[own[0]]
        threshold = .36 if labels[j]==current else .55
        if len(times)>=2:
            threshold *= .75
        accept = (not paired and margin>threshold and err[j]<min(err[own])
                  and (labels[j]==current or size>=10) and scores[j]<4.)
        # Demand a clear leading family before replacing the draft class.
        rival = min((scores[l] for l,g in enumerate(labels) if g!=labels[j]),default=np.inf)
        if current!=labels[j]:
            accept = (accept and margin>1.0 and rival-scores[j]>.18
                      and size>=13 and scores[j]<2.6)
        else:
            accept = accept and margin>.8
        labelled = False
        evidence = None
        if examples and size>=8:
            query = fingerprint(source[t*48:t*48+7680])
            matches = sorted((float(np.mean(abs(query-f))),note,vel)
                             for note,vel,f in examples if (note,vel) in keys and note not in SHELL)
            if len(matches)>=2:
                distance,note,vel = matches[1]
                evidence = distance
                if distance<.45 and note==matches[0][1] and not (paired and
                        bank[note,vel][0].endswith('hat')):
                    b,z = note,vel
                    labelled = True
                    accept = b!=n
        if accept:
            changes[t,n] = (b,z)
        report.append(dict(ms=t,old=n,note=b,velocity=z,voice=bank[b,z][0],distance=evidence,labelled=labelled,peers=len(times),
                           margin=margin,change=bool(accept),score=float(scores[j])))
    # A masked accent between two strong examples can inherit their identity
    # only if it already contains a crash and has some acoustic support.
    anchors = {r['ms']:r['note'] for r in report if r['change'] and r['labelled']}
    for r in report:
        t = r['ms']
        if r['change'] or r['distance'] is None or r['distance']>.8:
            continue
        if not any(k[0]==r['old'] and bank[k][0]=='crash' for k in keys):
            continue
        for u,note in anchors.items():
            if not 120<=t-u<=1000:
                continue
            if any(abs(j-t-(t-u))<.035*(t-u) and b==note for j,b in anchors.items()):
                z = next(r0['velocity'] for r0 in report if r0['ms']==u and r0['labelled'] and r0['note']==note)
                changes[t,r['old']] = (note,z)
                r.update(note=note,velocity=z,voice=bank[note,z][0],change=True,masked=True)
                break
    # Preserve the original layers if simultaneous proposals collide.
    occupied = {(t,n) for t,n,_ in events}
    for r in report:
        key = r['ms'],r['old']
        if key in changes:
            target = r['ms'],changes[key][0]
            if target in occupied:
                del changes[key]
                r.update(change=False,collision=True)
            else:
                occupied.add(target)
    return sorted((t,*changes.get((t,n),(n,v))) for t,n,v in events),report


def _bands(x):
    # 1 kHz bins with separate left and right envelopes.
    return spectrum(x).reshape(-1,13,20,2).sum(2)


def _apply(x,curve):
    # Overlap-add with square-root Hann windows. Only kit phases and
    # magnitudes enter synthesis. Interpolate the slow EQ between frames.
    w = np.sqrt(np.hanning(961)[:-1])[:,None]
    length = len(x)
    data = np.pad(x,((480,1440),(0,0)))
    y = np.zeros_like(data,dtype=float)
    freq = np.arange(481)*50
    for start in range(0,length+480,480):
        u = start/960
        lo = min(int(u),len(curve)-1)
        hi = min(lo+1,len(curve)-1)
        g = curve[lo]+(u-int(u))*(curve[hi]-curve[lo])
        gains = np.stack([np.interp(freq,np.r_[0,1500,np.arange(3500,16000,1000),18000,24000],
                          np.r_[0,g[0,c]*.5,g[:,c],g[-1,c]*.35,0]) for c in range(2)],axis=1)
        f = np.fft.rfft(data[start:start+960]*w,axis=0)
        y[start:start+960] += np.fft.irfft(f*10**(gains/20),axis=0)*w
    return y[480:480+length].astype('f')


def match(source,shell,metal,events,protected=()):
    """Fit slow colour, stereo position and faster amplitude separately."""
    for x in (source,shell,metal):
        validate(x,events)
        if x.shape!=source.shape:
            raise ValueError('Unaligned buses')
    src,bed,voice = map(_bands,(source,shell,metal))
    def smooth(x,width):
        return gaussian_filter1d(x,width,axis=0)
    target = np.maximum(src-bed,.25*src)
    weight = np.clip(1-bed.sum((1,2))/(src.sum((1,2))+1e-10),.05,1)
    active = np.clip((db(voice.mean((1,2)))+85)/16,0,1)
    mask = (weight*active)[:,None,None]
    def local(x):
        return gaussian_filter1d(smooth(mask*x,18),.75,axis=1)
    eq = np.clip(.88*(db(local(target))-db(local(voice))),-6,6)
    filtered = _apply(metal,eq*active[:,None,None])
    env = lambda a: smooth(a.sum(1),1.6)
    delta = db(env(target))-db(env(_bands(filtered)))
    delta = .65*delta.mean(1,keepdims=True)+.35*delta
    delta = smooth(np.clip(delta,-6,6),1)
    for t,n,_ in sorted(events):
        if n not in SHELL:
            i = round(t/20)
            if 3<=i<len(delta)-2:
                delta[i-3:i+1] = np.linspace(delta[i-3],delta[i+1],4)
    delta = smooth(delta,.65)*active[:,None]
    adjusted = filtered.copy()
    grid = np.arange(len(delta))*960+480
    for i in range(0,len(source),480000):
        stop = min(len(source),i+480000)
        for c in range(2):
            adjusted[i:stop,c] *= 10**(np.interp(np.arange(i,stop),grid,delta[:,c])/20)
    # Reject local regressions and keep the unprocessed kit in protected areas.
    def error(bus):
        return abs(db(src+1e-9)-db(_bands(shell+bus)+1e-9)).mean((1,2))
    improvement = smooth(error(metal)-error(adjusted),6)
    blend = smooth(np.clip((improvement+.05)/.25,0,1),2)
    for t in protected:
        blend[max(0,t//20-18):t//20+23] = 0
    for i in range(0,len(source),480000):
        stop = min(len(source),i+480000)
        a = np.interp(np.arange(i,stop),grid,blend)[:,None]
        adjusted[i:stop] = metal[i:stop]+a*(adjusted[i:stop]-metal[i:stop])
    output = shell+adjusted
    if np.max(abs(output))>=1:
        raise ValueError('Reduce common render gain for headroom')
    return output,dict(eq=eq,delta=delta,blend=blend)
