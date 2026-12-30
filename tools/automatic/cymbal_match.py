"""Kit-conditioned cymbal selection for aligned 48 kHz stereo stems."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt
from scipy.optimize import nnls
from .recovery import validate


def spectrum(x):
    """Time x (power, side, L, R) x half-octave-like bands, 20 ms frames."""
    frames = x[:len(x)//960*960].reshape(-1,960,2)
    f = np.fft.rfft(frames*np.hanning(960)[None,:,None],axis=1)
    left,right = f.transpose(2,0,1)
    p = np.stack([(abs(left)**2+abs(right)**2)/2,abs(left-right)**2/4,
                  abs(left)**2,abs(right)**2],axis=1)
    return np.add.reduceat(p,[2,6,15,32,55,78,100,124,152,184,220,260,310,360],
                           axis=2)[:,:,:-1]/172800


def fingerprint(p):
    # Emphasize the body over shell fundamentals. Keep temporal envelopes,
    # stereo position and width rather than matching brightness alone.
    y = p[:,:,4:]**.38
    y *= np.array([1,.65,.45,.45])[None,:,None]
    return y.ravel()/max(np.linalg.norm(y),1e-12)


def calibrate(samples, families):
    """Map (note, velocity) to isolated stereo recordings and family names."""
    bank = {}
    for key,x in samples.items():
        n,v = key
        validate(x,[(0,n,v)])
        if len(x)<19200:
            raise ValueError('Need at least 400 ms per sample')
        p = spectrum(x[:19200])
        if np.max(p[:5])>1e-10:
            bank[key] = (families[n],p,x)
    if not bank:
        raise ValueError('Empty kit')
    return bank


def isolate(p, maskers, bank):
    """Estimate ringing background, then jointly fit nearby known voices."""
    y = np.maximum(0,p[5:]-np.median(p[:4],axis=0)*np.exp(-np.arange(len(p)-5)/14)[:,None,None])
    parts = []
    for n,v,delay in maskers:
        keys = [k for k in bank if k[0]==n]
        if keys:
            q = bank[min(keys,key=lambda k:abs(k[1]-v))][1]
            idx = np.arange(len(y))-delay
            parts.append(q[idx.clip(0,19)]*((idx>=0)&(idx<20))[:,None,None])
    if parts:
        # Project shell energy using mostly low bands. For a coincident hat,
        # retain a portion of the common upper spectrum for the other voice.
        w = np.ones_like(y)
        w[:,1:] *= .5
        w[:,:,:4] *= 2
        a = np.stack(parts)
        matrix = (a*w).reshape(len(a),-1).T
        norm = np.maximum(np.linalg.norm(matrix,axis=0),1e-12)
        gains = nnls(matrix/norm,(y*w).ravel())[0]/norm
        y = np.maximum(y*.08,y-.90*np.einsum('i,ijkl->jkl',gains,a))
    return y


def resonance(x):
    """Whiten the broad envelope to compare narrow ringing peaks."""
    frames = x[:len(x)//3840*3840].reshape(-1,3840,2)
    f = np.fft.rfft(frames*np.hanning(3840)[None,:,None],axis=1)
    log = np.log(np.sum(abs(f)**2,axis=(0,2))[200:1280]+1e-10)
    detail = gaussian_filter1d(log,1)-gaussian_filter1d(log,12)
    return detail/max(1e-12,np.linalg.norm(detail))


def analyse(source, clean, events, bank, protected=()):
    """Rank notes at each existing cymbal onset. No edits at this stage."""
    validate(source,events)
    if clean.shape!=source.shape:
        raise ValueError('Unaligned source views')
    validate(clean,[])
    labels = {n:f for (n,v),(f,p,x) in bank.items() if f!='shell'}
    keys = [k for k in bank if k[0] in labels]
    if not keys:
        return []
    fine = np.stack([resonance(bank[k][2][:19200]) for k in keys])
    cache, observations = {}, []
    times = sorted({t for t,n,v in events})
    for t,n,v in events:
        if n not in labels or t<100 or any(abs(t-u)<250 for u in protected):
            continue
        end = next((u for u in times if u>t+32),len(source)//48)
        length = min(20,(end-t)//20,(len(source)//48-t)//20)
        if length<5:
            continue
        if length not in cache:
            cache[length] = np.stack([fingerprint(bank[k][1][:length]) for k in keys])
        near = [(m,z,round((u-t)/20)) for u,m,z in events
                if abs(t-u)<=32 and (t,n)!=(u,m)]
        sig, ranks = [], []
        for x in (source,clean):
            p = spectrum(x[(t-100)*48:t*48+960*length])
            y = isolate(p,near,bank)
            a = fingerprint(y)
            sig.append(fingerprint(y[:5]))
            peaks = resonance(x[t*48:t*48+960*length])
            ranks.append(cache[length]@a+.03*(fine@peaks))
        if min(map(np.max,ranks))<.5:
            continue
        observations.append((t,n,v,length,near,np.mean(sig,axis=0),np.array(ranks)))
    # Clearer hits are anchors only within this recording. Avoid using an
    # onset as its own neighbor, and cap support from recurring phrases.
    anchors = [o for o in observations if o[3]>=9 and not o[4]
               and o[6].max(axis=1).min()>.84]
    result = []
    for t,n,v,length,near,sig,ranks in observations:
        peers = sorted([(float(sig@o[5]),i) for i,o in enumerate(anchors)
                        if abs(o[0]-t)>400 and sig@o[5]>.94],reverse=True)[:6]
        local = ranks.mean(axis=0)
        scores = local.copy()
        if len(peers)>=2:
            consensus = np.mean([anchors[i][6].mean(axis=0) for _,i in peers],axis=0)
            scores += np.clip(.24*(consensus-local),-.018,.018)
        # One velocity per note, one vote per class, regardless of aliases.
        order = np.argsort(-scores,kind='stable')
        best = {}
        for j in order:
            m,z = keys[j]
            best.setdefault(m,dict(note=m,velocity=z,family=labels[m],score=float(scores[j]),
                                   views=ranks[:,j].tolist()))
        result.append(dict(ms=t,note=n,velocity=v,frames=length,peers=len(peers),
                           choices=list(best.values())))
    return result


def distance(target, mix):
    # Independent waveform comparison. Include phase interactions with the
    # backing, avoid chasing very quiet bins and snare fundamentals.
    ref = target[:,:,4:]
    test = spectrum(mix)[:,:,4:]
    floor = max(ref.mean()*.10,1e-10)
    db = 10*np.log10((test+floor)/(ref+floor))
    return float(np.mean(np.abs(db)*np.array([1,.7,.5,.5])[None,:,None]))


_TREBLE = butter(3,(5000,15000),btype='bandpass',fs=48000,output='sos')


def _rms(x):
    # Check all samples, including transient peaks at analysis window boundaries.
    y = sosfilt(_TREBLE,x[:len(x)//2400*2400],axis=0)
    return 10*np.log10(1e-10+np.mean(y.reshape(-1,2400,2)**2,axis=1))


def _levels(p):
    # Compare broad stereo levels separately from detailed colour.
    energy = p[:,2:,6:12].sum(axis=2)
    return 10*np.log10(energy[:len(energy)//2*2].reshape(-1,2,2).mean(axis=1)+1e-10)


def _group(family):
    return 'hat' if family.endswith('hat') else family


def select(source, baseline, events, layers, bank, analysis, protected=()):
    """Replace only exact additive voices. Return mix, MIDI and audit rows.

    layers maps (ms,note) to the contribution already present in baseline.
    The host must supply isolated, post-gain layers including their tails.
    """
    validate(baseline,events)
    if source.shape!=baseline.shape:
        raise ValueError('Unaligned render')
    validate(source,[])
    out = baseline.copy()
    rows = {(t,n):v for t,n,v in events}
    report = []
    for item in sorted(analysis,key=lambda r:r['ms']):
        t,n = key = item['ms'],item['note']
        if key not in layers or key not in rows:
            continue
        i = t*48
        old = layers[key]
        validate(old,[])
        size = min(len(old),len(out)-i)
        length = min(size,item['frames']*960)
        if length<4800 or any(t-250<=u<=t+size/48+250 for u in protected):
            continue
        section = out[i:i+size]
        bed = section[:length]-old[:length]
        target = spectrum(source[i:i+length])
        before = distance(target,section[:length])
        choices = item['choices']
        prior = next(c for c in choices if c['note']==n)
        log = dict(ms=t,note=n,before=before,after=before,peers=item['peers'],
                   predicted=choices[0]['family'],selected=n,velocity=rows[key])
        report.append(log)
        best = before
        winner = None
        old_power = spectrum(old[:length])[:,0,4:].sum()
        if old_power<1e-9:
            continue
        tail = min(size,48000)
        tail_target = spectrum(source[i+length:i+tail]) if tail-length>=960 else None
        tail_base = distance(tail_target,section[length:tail]) if tail_target is not None else 0
        rms = _rms(source[i:i+tail])
        baseline_error = abs(rms-_rms(section[:tail]))
        reference = _levels(spectrum(source[i:i+tail]))
        errors = abs(reference-_levels(spectrum(section[:tail])))
        concurrent = {_group(q['family']) for u,b,_ in events if abs(u-t)<35 and (u,b)!=key
                      for q in choices if q['note']==b}
        for c in choices:
            m = c['note']
            if m==n or (t,m) in rows or c['score']<choices[0]['score']-.045:
                continue
            cross = c['family']!=prior['family']
            margin = .025 if cross else .002
            if min(np.subtract(c['views'],prior['views']))<margin:
                continue
            if cross and c['family']!=choices[0]['family']:
                continue
            if _group(c['family']) in concurrent or (cross and item['frames']<8):
                continue
            if c['score'] < prior['score']+margin:
                continue
            # Re-render two neighboring velocities, normalized to the old
            # hit's energy so a louder sample has no automatic advantage.
            options = sorted([k for k in bank if k[0]==m],
                             key=lambda k:abs(k[1]-c['velocity']))[:2]
            for k in options:
                _,p,x = bank[k]
                if len(x)<size:
                    continue
                gain = np.sqrt(old_power/max(1e-12,p[:length//960,0,4:].sum()))
                if not .12<=gain<=5:
                    continue
                for trim in (0,-1.5,1.5):
                    level = gain*10**(trim/20)
                    loss = distance(target,bed+x[:length]*level)
                    cost = loss+.025*abs(trim)+(.12 if cross else 0)+.001*abs(k[1]-rows[key])
                    if cost<best and tail_target is not None:
                        later = section[length:tail]-old[length:tail]+x[length:tail]*level
                        penalty = distance(tail_target,later)-tail_base
                        if penalty>.04:
                            continue
                        cost += .6*max(0,penalty)
                    if cost<best:
                        trial = section[:tail]-old[:tail]+x[:tail]*level
                        delta = abs(reference-_levels(spectrum(trial)))-errors
                        if delta.mean()>.01 or delta[:5].mean()>.12:
                            continue
                        difference = abs(rms-_rms(trial))-baseline_error
                        if difference.mean()>.005 or difference[:4].mean()>.08:
                            continue
                        best,winner = cost,(k,level)
        if winner is None or before-best<max(.06,.035*before):
            continue
        (m,z),gain = winner
        replacement = bank[m,z][2][:size].copy()*gain
        fade = min(24000,(size-length)//2)
        if fade:
            replacement[-fade:] *= np.linspace(1,0,fade)[:,None]
        candidate = section-old[:size]+replacement
        after = distance(target,candidate[:length])
        if tail_target is not None and distance(tail_target,candidate[length:tail])>tail_base+.04:
            continue
        if after>=before or np.max(np.abs(candidate))>=1:
            continue
        if (abs(rms-_rms(candidate[:tail]))-baseline_error).mean()>.005:
            continue
        section[:] = candidate
        del rows[key]
        rows[t,m] = z
        log.update(selected=m,velocity=z,after=after,gain=float(gain))
    return out,sorted((t,n,v) for (t,n),v in rows.items()),report
