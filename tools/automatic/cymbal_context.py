"""Offline, source-led cymbal analysis. 48 kHz stereo. Times in ms."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from .recovery import validate

SHELL = {35,36,37,38,40,41,43,45,47,48,50}
HOP = 240


def _db(p):
    return 10*np.log10(1e-14+p)


def frames(x):
    """15 ms Hann, 5 ms step. Keep stereo and side power separately."""
    v = np.lib.stride_tricks.sliding_window_view(
        np.pad(x,((360,360),(0,0))),720,axis=0)[::HOP]
    buffers = []
    for i in range(0,len(v),384):
        f = np.fft.rfft(v[i:i+384]*np.hanning(720),axis=2)
        p = np.stack([abs(f[:,0])**2,abs(f[:,1])**2,abs(f[:,0]-f[:,1])**2*.25],axis=1)
        buffers.append(np.add.reduceat(p,[1,5,14,30,45,60,78,99,123,150,180,216,255],
                                      axis=2)[:,:,:-1]/97200)
    return np.concatenate(buffers)


def _novelty(p):
    h = gaussian_filter1d(p[:,:2,4:].mean(1),1,axis=0)
    # Compare each band against its own local decay, suppress isolated bins.
    floor = max(1e-10,np.percentile(h.sum(1),92)*.0004)
    past = np.pad(h,((9,0),(0,0)),mode='edge')
    slow = np.median(np.stack([past[i:i+len(h)] for i in (0,2,4,5)]),axis=0)
    growth = _db(h+floor)-_db(slow+floor)
    fast = _db(h+floor)-_db(past[6:6+len(h)]+floor)
    return np.median(growth,axis=1)*.52+np.median(fast,axis=1)*.48


def strikes(raw,clean):
    """Independent onset search, including attacks absent from the draft."""
    score = np.minimum(_novelty(raw),_novelty(clean))
    peaks = find_peaks(score,height=2.9,prominence=2.4,distance=6)[0]
    hits = []
    for i in peaks:
        if i<4 or i+8>=len(raw):
            continue
        # A smooth ramp can have a large ratio near silence. Require a
        # concentrated step and energy after the attack.
        p = raw[:, :2,4:]
        early = p[i:i+4].mean()
        late = p[i+4:i+8].mean()
        if early<1e-10 or late>early*5 or score[i]<1.35*max(0,score[i-3]):
            continue
        # A steep ratio during a fade-in is not necessarily a strike.
        if (i+16<len(p) and late>early*2 and p[i+8:i+16].mean()>early*4
                and raw[i:i+6,:2,:3].mean()<early*2):
            continue
        hits.append((int(i)*5,float(score[i])))
    return hits


def _residual(p,i,count):
    left = p[max(0,i-12):max(0,i-2)]
    y = p[i:i+count*4]
    bg = np.median(left,axis=0) if len(left) else np.zeros_like(y[0])
    diff = np.maximum(0,y-bg*np.exp(-np.arange(len(y))[:,None,None]/75))
    return diff.reshape(count,4,3,-1).mean(1)


def _unit(a):
    return a/max(np.linalg.norm(a),1e-12)


def _shape(p):
    # Decay and coloration get separate weighting. Shell fundamentals
    # are used to estimate masking but excluded from the final match.
    bright = p[:,:,4:]
    body = bright[:,:2].mean(1)
    env = body.sum(1)
    return np.r_[_unit((body**.42).ravel()),.6*_unit(env**.48),
                 .55*_unit(bright.sum(0).ravel()**.48),
                 .6*_unit(body.sum(0)**.6)]


def _ring(x):
    # Compare resonances after removing broad EQ differences.
    frames = x[:len(x)//1920*1920].reshape(-1,1920,2)
    f = np.fft.rfft(frames*np.hanning(1920)[None,:,None],axis=1)
    log = _db(np.mean(abs(f)**2,axis=(0,2))[120:640])
    return _unit(gaussian_filter1d(log,.7)-gaussian_filter1d(log,7))


def dictionary(bank):
    return {key:(family,frames(x[:20160]),_ring(x[:19200])) for key,(family,_,x) in bank.items()}


def _strip_shell(p,near,templates):
    y = p.copy()
    for note,vel in near:
        keys = [k for k in templates if k[0]==note]
        if not keys:
            continue
        k = min(keys,key=lambda k:abs(k[1]-vel))
        shell = _residual(templates[k][1],0,len(y))
        a = shell[:4,:2,:4].ravel()
        gain = (y[:4,:2,:4].ravel()@a)/max(a@a,1e-18)
        y = np.maximum(0,y-.96*gain*shell)
    return y


def _rank(matrix,keys,labels,query):
    scores = matrix@query
    order = np.argsort(-scores)
    top = {}
    for j in order:
        top.setdefault(labels[j],(keys[j],float(scores[j])))
    return top


def recurrences(source,attacks):
    """Look for repeated waveforms underneath a wash. No beat assumption."""
    from scipy.signal import fftconvolve
    output = {}
    high = _high(source,4000).mean(1)
    size = 2880
    energy = np.r_[0.,np.cumsum(high.astype(float)**2)]
    for t,score in attacks:
        start = t*48
        if start+size>=len(high) or score<4:
            continue
        clip = high[start:start+size]
        lo = start+3840
        hi = min(len(high),start+48000)
        if hi-lo<size:
            continue
        total = energy[lo+size:hi+1]-energy[lo:hi-size+1]
        sim = fftconvolve(high[lo:hi],clip[::-1],mode='valid')
        sim /= np.sqrt(np.maximum(1e-14,total*np.sum(clip*clip)))
        for j in find_peaks(sim,height=.42,distance=3360)[0]:
            u = round((lo+j)/240)*5
            if (not any(abs(u-b)<32 for b,_ in attacks)
                    and not any(abs(u-b)<32 for b in output)):
                output[u] = t
    return output


def _atom(p):
    # Linear power allows concurrent voices to add independently.
    y = p[:,:2,4:]
    return _unit(gaussian_filter1d(y,1,axis=0).ravel())


def _pairs(atoms,labels):
    # Precompute allowed pairs once per context length.
    idx = np.array([0 if g.endswith('hat') else 1+labels.index(g) for g in labels])
    gram = atoms@atoms.T
    i,j = np.where(np.triu((idx[:,None]!=idx[None,:]) & (gram<.87),1))
    return i,j,gram[i,j]


def _pair(atoms,pairs,labels,y):
    # Joint two-atom projection. The strongest single may be neither
    # instrument when the attack and decay belong to separate voices.
    dots = atoms@_atom(y)
    i,j,cross = pairs
    if not len(i):
        return []
    beta = (dots[j]-cross*dots[i])/(1-cross**2)
    alpha = dots[i]-beta*cross
    fit = np.where(np.minimum(alpha,beta)>.20,alpha*dots[i]+beta*dots[j],0)
    k = int(np.argmax(fit))
    single = dots.max()**2
    if fit[k]<.83 or fit[k]-single<max(.022,.31*(1-single)):
        return []
    return sorted([labels[i[k]],labels[j[k]]])


def identify(raw,clean,events,templates,source=None):
    """Jointly compare new attacks and draft hits. Never assume a grid."""
    attacks = strikes(raw,clean)
    copies = recurrences(source,attacks) if source is not None else {}
    # Codec repetition alone does not establish a strike.
    copies = {t:u for t,u in copies.items() if all(
        p[t//5:t//5+12,:2,4:].mean()>1.08*p[t//5-8:t//5,:2,4:].mean()
        for p in (raw,clean))}
    attacks = sorted(attacks+[(t,0.) for t in copies])
    metal = sorted({t for t,n,z in events if n not in SHELL})
    times = [t for t,_ in attacks]
    pending = []
    for t in metal:
        if not any(abs(t-u)<=28 for u in times):
            pending.append(dict(ms=t,state='no clear attack'))
    keys = [k for k,(g,p,_) in templates.items() if g!='shell']
    if not keys:
        raise ValueError('Missing cymbal samples')
    labels = [templates[k][0] for k in keys]
    fine = np.stack([templates[k][2] for k in keys])
    cache, atoms, pairs, observations = {}, {}, {}, []
    for j,(t,score) in enumerate(attacks):
        i = t//5
        # Backtrack to the leading edge for template comparisons. Use a
        # co-located draft time only if the independent detector fired.
        near_time = min((u for u,n,v in events if abs(u-t)<=12),key=lambda u:abs(u-t),default=None)
        if near_time is not None:
            i = round(near_time/5)
        elif t not in copies and i>=3:
            h = raw[i-3:i+1,:2,4:].mean(axis=(1,2))
            i -= min(2,3-int(np.argmin(h)))
        end = times[j+1] if j+1<len(times) else len(raw)*5
        count = min(20,(end-t)//20,(len(raw)-i)//4)
        if count<4:
            pending.append(dict(ms=t,state='short overlap'))
            continue
        near = [(n,v) for u,n,v in events if n in SHELL and abs(t-u)<=25]
        if count not in cache:
            cache[count] = np.stack([_unit(_shape(_residual(templates[k][1],0,count))) for k in keys])
            atoms[count] = np.stack([_atom(_residual(templates[k][1],0,count)) for k in keys])
            pairs[count] = _pairs(atoms[count],labels)
        views = []
        for p in (raw,clean):
            y = _strip_shell(_residual(p,i,count),near,templates)
            views.append(_unit(_shape(y)))
        a = _strip_shell(_residual(raw,i,count),near,templates)
        high = a[:,:2,4:].sum()
        threshold = max(({36:.00045,35:.00045,38:.0016}.get(n,.019) for n,v in near),default=0.)
        if high<1e-9 or (near and high<threshold*raw[i:i+count*4,:2,:4].sum()):
            pending.append(dict(ms=t,state='shell dominated'))
            continue
        matrix = cache[count]
        if source is not None and count>=6:
            ring = _ring(source[i*HOP:i*HOP+count*960])
            matrix = np.column_stack([matrix,.024*(fine@ring)])
            views = [np.r_[q,1.] for q in views]
        ranks = [_rank(matrix,keys,labels,q) for q in views]
        one,two = [list(r) for r in ranks]
        family = one[0]
        key,fit = ranks[0][family]
        gap = min(r[family][1]-max((v[1] for g,v in r.items() if g!=family),default=0)
                  for r in ranks)
        obs = dict(ms=t,state='strike',lift=score,family=family,note=key[0],
                   velocity=key[1],alternative=one[1] if len(one)>1 else None,
                   fit=fit,margin=gap,agree=family==two[0],shell=bool(near),
                   draft=[n for u,n,v in events if n not in SHELL and abs(t-u)<=28])
        if count>=6 and fit>.76:
            pair = _pair(atoms[count],pairs[count],labels,a)
            if pair and pair==_pair(atoms[count],pairs[count],labels,y):
                obs['possible_pair'] = pair
        if t in copies:
            obs['repeat_of'] = copies[t]
        observations.append((obs,_unit(_shape(a[:4])),count))
    # Transfer only from clear, separate hits. Do not vote by alias count.
    anchors = [(o,s) for o,s,c in observations if not o['shell'] and c>=8 and
               o['fit']>.90 and o['margin']>.01 and o['lift']>5]
    for o,s,c in observations:
        peers = sorted([(float(s@a),r['ms'],r['family'],r['note']) for r,a in anchors
                        if abs(r['ms']-o['ms'])>400 and s@a>.965],reverse=True)[:6]
        o['peers'] = len(peers)
        o['confident'] = not o.get('possible_pair') and o['agree'] and o['lift']>4 and o['fit']>.88 and o['margin']>.009 and c>=6
        if len(peers)>=3:
            fam = max(sorted({r[2] for r in peers}),key=lambda g:sum(r[2]==g for r in peers))
            votes = [r for r in peers if r[2]==fam]
            if len(votes)>=.75*len(peers) and fam in (o['family'],o['alternative']):
                o['recurring'] = fam
                if not o['confident'] and o['fit']>.86:
                    o.update(inferred=True,recurring_note=votes[0][3])
    by_time = {o['ms']:o for o,_,_ in observations}
    for o,_,_ in observations:
        parent = by_time.get(o.get('repeat_of'))
        if parent:
            o.update(family=parent['family'],note=parent['note'],velocity=parent['velocity'],
                     confident=parent['confident'],inferred=True)
    return sorted(pending+[o for o,_,_ in observations],key=lambda o:o['ms'])


def context(raw,clean,events,observations,protected=()):
    """Continuous evidence independent of whether a note was recognized."""
    high = raw[:,:2,4:].mean(1).sum(1)
    body = raw[:,:2,:4].mean(1).sum(1)
    db = _db(gaussian_filter1d(high,2))
    clean_db = _db(gaussian_filter1d(clean[:,:2,4:].mean(1).sum(1),2))
    floor = max(-82,np.percentile(db,92)-35)
    strength = np.clip((db-floor)/10,0,1)*np.clip((clean_db-max(-85,np.percentile(clean_db,92)-38))/10,0,1)
    # A sustained wash may be present even when no individual hit qualifies.
    trend = gaussian_filter1d(db,6)
    slope = trend-np.roll(trend,16)
    slope[:16] = 0
    phase = np.where(strength<.12,0,np.where(slope>3,2,1))
    guard = np.zeros(len(raw))
    cym = np.zeros(len(raw))
    lock = np.zeros(len(raw),bool)
    for t,n,_ in events:
        j = t//5
        if n in SHELL:
            guard[max(0,j-2):j+(9 if n in (38,40) else 6)] = 1
        else:
            cym[max(0,j-1):j+40] = 1
    for o in observations:
        if o['state']=='strike' and (o['confident'] or o['draft'] or o.get('inferred')):
            j = o['ms']//5
            phase[j:j+5] = 3
            cym[j:j+50] = 1
    for t in protected:
        lock[max(0,t//5-50):t//5+65] = True
    # Reject low-frequency bleed in gaps, leave a path for quiet decays.
    ratio = _db(high)-_db(body)
    evidence = np.maximum(cym,np.clip((ratio+17)/13,0,1))
    broad = np.clip((ratio+7)/9,0,1)
    mix = strength*evidence*(1-gaussian_filter1d(guard,1.3))
    mix = gaussian_filter1d(mix,2)
    mix *= 1-gaussian_filter1d(lock.astype(float),3)
    mix[lock] = 0
    phase[lock] = 0
    return phase,mix,broad,guard


def _high(x,hz):
    from scipy.signal import butter,sosfiltfilt
    return sosfiltfilt(butter(4,hz,fs=48000,btype='high',output='sos'),x,axis=0).astype('f')


def preserve(source,baseline,raw,clean,events,observations,protected=()):
    """Restore source cymbal colour in the audio, without editing MIDI."""
    validate(source,events)
    validate(baseline,events)
    if source.shape!=baseline.shape or raw.shape!=clean.shape or len(raw)!=len(source)//HOP+1:
        raise ValueError('Unaligned context')
    phase,amount,broad,guard = context(raw,clean,events,observations,protected)
    out = baseline.copy()
    # Subtract only the replaced part. Lower crossover for shell-free washes.
    # A smooth decay in the source should not retrigger a full kit sample.
    grid = np.arange(len(amount))*HOP
    for low,high,weight in [(4500,None,.96*amount),
                            (1800,4500,.92*amount*broad),
                            (650,1800,.87*amount*broad**2)]:
        src = _high(source,low)
        prev = _high(baseline,low)
        if high:
            src -= _high(source,high)
            prev -= _high(baseline,high)
        for i in range(0,len(out),480000):
            sl = slice(i,min(i+480000,len(out)))
            a = np.interp(np.arange(sl.start,sl.stop),grid,weight)[:,None]
            out[sl] += src[sl]*np.sin(a*np.pi/2)+prev[sl]*(np.cos(a*np.pi/2)-1)
    # Protect the peak and reject any transient that exceeds headroom.
    peak = maximum_filter1d(np.max(abs(out),axis=1),size=1441)
    hot = np.flatnonzero(peak>.995)
    if len(hot):
        gain = gaussian_filter1d((peak>.995).astype(float),120,truncate=4)
        out += (baseline-out)*gain[:,None]
    for t in protected:
        region = slice(max(0,(t-150)*48),(t+250)*48)
        out[region] = baseline[region]
    return out,phase
