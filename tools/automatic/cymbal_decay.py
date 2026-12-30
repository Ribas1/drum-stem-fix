"""MIDI-only articulation and decay matching. Aligned 48 kHz stereo."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .recovery import validate


def _db(p):
    return 10*np.log10(p+1e-11)


def profile(x):
    """10 ms stereo bands and side energy."""
    a = x[:len(x)//480*480].reshape(-1,480,2)
    result = []
    for j in range(0,len(a),512):
        f = np.fft.rfft(a[j:j+512]*np.hanning(480)[None,:,None],axis=1)
        p = np.concatenate((abs(f)**2,abs(f[:,:,:1]-f[:,:,1:])**2*.25),axis=2)
        result.append(np.add.reduceat(p,[32,46,65,88,116,146,170],axis=1)[:,:-1]/43200)
    return np.concatenate(result)


def envelope(p):
    return _db(p[...,:2].sum(-2).mean(-1))


def openness(p):
    """Continuous proxy from energy remaining after the initial strike."""
    level = envelope(p)
    fall = level[...,:5].mean(-1)-level[...,8:16].mean(-1)
    return np.clip((20-fall)/19,0,1)


def peaks(x):
    f = x[:len(x)//1920*1920].reshape(-1,1920,2)
    y = _db(np.mean(abs(np.fft.rfft(f*np.hanning(1920)[None,:,None],axis=1))**2,
                    axis=(0,2))[110:620])
    y = gaussian_filter1d(y,.85)-gaussian_filter1d(y,8)
    return y/max(1e-9,np.linalg.norm(y))


def _family(label):
    return 'hat' if label.endswith('hat') else label


def _loss(target,p):
    # Compare envelope, envelope shape, timbre and stereo separately.
    delta = envelope(p)-envelope(target)
    shape = delta-delta[...,:4].mean(-1,keepdims=True)
    spec = _db(p.mean(-3))-_db(target.mean(-3))
    return (.53*np.mean(abs(delta),axis=-1)+.27*np.mean(abs(shape),axis=-1)
            +.20*np.mean(abs(spec),axis=(-1,-2)))


def propose(source,baseline,rows,bank,gain=1.,protected=()):
    validate(source,rows)
    validate(baseline,rows)
    if source.shape!=baseline.shape or gain<=0:
        raise ValueError('Unaligned audio or invalid gain')
    labels = {n:g for (n,v),(g,_,_) in bank.items()}
    keys = [k for k in bank if _family(labels[k[0]]) in ('hat','crash','splash','China')]
    if not keys or min(len(bank[k][2]) for k in keys)<19200:
        raise ValueError('Need 400 ms cymbal samples')
    kit = np.stack([profile(bank[k][2][:19200]) for k in keys])*gain**2
    rings = np.stack([peaks(bank[k][2][:19200]) for k in keys])
    ref,base = profile(source),profile(baseline)
    result,log = [],[]
    rows = sorted(map(tuple,rows))
    for t,n,v in rows:
        kind = _family(labels.get(n,''))
        i = round(t/10)
        next_ms = next((u for u,b,z in rows if u>t+32),t+400)
        size = min((next_ms-t)//10,40,len(ref)-i)
        other = [(b,z) for u,b,z in rows if abs(u-t)<32 and (u,b)!=(t,n)]
        if (kind not in ('hat','crash','splash','China') or size<14 or i<7
                or any(abs(u-t)<400 for u in protected)
                or any(b in labels and labels[b]!='shell' for b,z in other)):
            result.append((t,n,v))
            continue
        target = ref[i:i+size]
        actual = base[i:i+size]
        # Estimate pre-existing ringing and concurrent shell contribution.
        decay = np.exp(-np.arange(size)/22)[:,None,None]
        bg = np.median(ref[i-6:i-1],axis=0)*decay
        bed = np.median(base[i-6:i-1],axis=0)*decay
        if other:
            bed[:4] = np.maximum(bed[:4],actual[:4]*.35)
            bg[:4] = np.maximum(bg[:4],target[:4]*.35)
        residual = np.maximum(target-bg,.04*target)
        if envelope(residual[:6]).max()<-60:
            result.append((t,n,v))
            continue
        is_hat = kind=='hat'
        candidates = [j for j,(b,z) in enumerate(keys)
                      if (_family(labels[b])=='hat')==is_hat and abs(v-z)<=39]
        if not candidates:
            result.append((t,n,v))
            continue
        simulated = kit[candidates,:size]+bed
        before = float(_loss(target,actual))
        cost = _loss(target,simulated)
        desired = float(openness(residual))
        observed = float(openness(np.maximum(actual-bed,actual*.04)))
        if is_hat:
            cost += 2.4*abs(openness(kit[candidates,:size])-desired)
            before += 2.4*abs(observed-desired)
        else:
            lo = i*480
            ring = peaks(source[lo:lo+size*480])
            cost -= 1.6*(rings[candidates]@ring)
            before -= 1.6*float(peaks(baseline[lo:lo+size*480])@ring)
        cost += np.array([.008*abs(keys[j][1]-v)+.3*(keys[j][0]!=n) for j in candidates])
        idx = int(np.argmin(cost))
        b,z = keys[candidates[idx]]
        if (b,z)!=(n,v) and before-cost[idx]>.72:
            result.append((t,b,z))
            log.append(dict(ms=t,old=(n,v),new=(b,z),kind=kind,window=size,
                            target=float(desired),measured=observed,benefit=float(before-cost[idx])))
        else:
            result.append((t,n,v))
    return sorted(result),log


def assess(source,baseline,trial,changes):
    """Check a real kit bounce, including the transition into the next hit."""
    for x in (source,baseline,trial):
        validate(x,[])
        if x.shape!=source.shape:
            raise ValueError('Unaligned bounce')
    ref,a,b = map(profile,(source,baseline,trial))
    checks = []
    for r in changes:
        i = round(r['ms']/10)
        end = i+r['window']
        x,y,z = [p[i:end] for p in (ref,a,b)]
        advantage = float(_loss(x,y)-_loss(x,z))
        diff = abs(envelope(x)-envelope(y))-abs(envelope(x)-envelope(z))
        attack,tail = float(diff[:5].mean()),float(diff[7:].mean())
        sl = slice(end,end+12)
        spill = float(_loss(ref[sl],a[sl])-_loss(ref[sl],b[sl])) if len(ref[sl])>=5 else 0.
        fall = float(abs(openness(x)-openness(y))-abs(openness(x)-openness(z)))
        keep = (advantage>.3 and attack>-.9 and tail>-.25 and spill>-.9
                and (r['kind']!='hat' or fall>-.055))
        checks.append(dict(**r,keep=bool(keep),score=advantage,attack=attack,
                           tail=tail,transition=spill,openness_gain=fall))
    return checks


def retain(rows,checks):
    edits = {(r['ms'],*r['old']):r['new'] for r in checks if r['keep']}
    result = sorted((t,*edits.get((t,n,v),(n,v))) for t,n,v in rows)
    if len(set((t,n) for t,n,v in result))!=len(result):
        raise ValueError('Duplicate MIDI events')
    return result
