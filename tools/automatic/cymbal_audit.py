"""M27. Compare locally isolated cymbal edits against a frozen render."""
import numpy as np
from scipy.signal import find_peaks, butter, sosfilt
from .cymbal_context import SHELL
from .cymbal_decay import profile, envelope, _db
from .recovery import validate


def _group(label):
    if label.endswith('hat'):
        return 'hat'
    if label in ('crash','China'):
        return 'accent'
    return label


def _aligned(rows,*tracks):
    for x in tracks:
        validate(x,rows)
        if x.shape!=tracks[0].shape:
            raise ValueError('Unaligned audio')


def propose(source,base,shell,rows,bank,gain=1.,protected=()):
    """Use 10 ms frames. Compare transient rise with the preceding tail."""
    _aligned(rows,source,base,shell)
    keys = [k for k in bank if k[0] not in SHELL and bank[k][0]!='shell']
    if not keys or gain<=0 or not np.isfinite(gain):
        raise ValueError('Missing cymbal bank or invalid gain')
    labels = {n:bank[n,v][0] for n,v in keys}
    kit = np.stack([profile(bank[k][2][:19200]) for k in keys])*gain**2
    if kit.shape[1]!=40:
        raise ValueError('Need 400 ms samples')
    ref,old,bed = map(profile,(source,base,shell))
    src,cur = map(envelope,(ref,old))
    events = sorted(map(tuple,rows))
    metals = [r for r in events if r[1] not in SHELL]
    # Include independently observed attacks and shell-aligned candidates.
    rise = src-np.roll(src,3)
    peaks = find_peaks(rise,height=5,distance=8)[0]
    times = {t for t,_,_ in events}
    times.update(int(i*10) for i in peaks if not any(abs(t-i*10)<45 for t,_,_ in events))
    options = []
    for t in sorted(times):
        i = round(t/10)
        if i<9 or i+45>=len(src) or any(abs(u-t)<650 for u in protected):
            continue
        here = [r for r in metals if abs(r[0]-t)<65]
        if len(here)>1 or (here and here[0][0]!=t):
            continue
        length = min(36,next(((u-t)//10 for u,_,_ in events if u>t+32),36))
        if length<11:
            continue
        section = slice(i,i+length)
        a,b = src[section],cur[section]
        before = np.median(src[i-7:i-2])
        attack = np.max(a[:4])-before
        extra = np.max(b[:4])-np.median(cur[i-7:i-2])
        diff = np.mean(a[:5]-b[:5])
        shell_hit = any(abs(t-u)<32 and n in SHELL for u,n,_ in events)
        tail = np.median(ref[i-7:i-2],axis=0)*np.exp(-np.arange(length)/24)[:,None,None]
        clean = np.maximum(ref[section]-bed[section]-tail,0)
        if not here:
            if (attack<5 or diff<3 or np.mean(a[:5])<-55 or
                    np.mean(a[4:9]-b[4:9])<2 or np.mean(envelope(clean)[3:9])<-58):
                continue
            kind,oldrow = 'add',None
            candidates = list(range(len(keys)))
        else:
            oldrow = here[0]
            _,note,v = oldrow
            if note not in labels:
                continue
            if attack<1.6 and extra>5 and diff<-3 and np.max(a[:6])<before+2:
                options.append((float(extra-attack),t,'tail',oldrow,None,shell_hit))
                continue
            if np.mean(a[:5])<-59 or attack<2:
                continue
            kind = 'voice'
            candidates = [j for j,(n,z) in enumerate(keys)
                          if _group(labels[n])==_group(labels[note])]
        # Score the residual in stereo including side energy. Limit the
        # influence of the first 30 ms when a drum masks the cymbal.
        target = np.maximum(clean,.08*ref[section])
        sample = kit[candidates,:length]
        level = envelope(target)
        delta = envelope(sample)-level
        start = 3 if shell_hit else 0
        trim = np.clip(np.median(delta[:,start:],axis=1),-8,8)
        shape = np.mean(abs(delta[:,start:]-trim[:,None]),axis=1)
        colour = _db(sample[:,start:].mean(1))-_db(target[start:].mean(0))
        loss = .5*shape+.4*np.mean(abs(colour-trim[:,None,None]),axis=(1,2))+.1*abs(trim)
        j = int(loss.argmin())
        n,z = keys[candidates[j]]
        if kind=='add':
            if loss[j]>4.5 or any(abs(t-u)<95 and h==n for u,h,_ in metals):
                continue
            priority = diff+attack*.3-loss[j]
        else:
            own = min(loss[l] for l,c in enumerate(candidates) if keys[c][0]==note)
            gap = own-loss[j]
            if n!=note and gap>.55 and loss[j]<4 and length>=15:
                priority = gap+np.mean(abs(a-b))
            elif abs(diff)>2.0:
                kind,n = 'accent',note
                z = int(np.clip(v+np.clip(round(diff*2),-14,14),1,127))
                if z==v:
                    continue
                priority = abs(diff)
            else:
                continue
        options.append((float(priority),t,kind,oldrow,(t,n,z),shell_hit))
    selected = []
    for score,t,kind,old,new,paired in sorted(options,reverse=True):
        if all(abs(t-r['ms'])>=900 for r in selected):
            masked = (kind=='voice' and labels[new[1]]=='open hat'
                      and labels[old[1]]!='open hat'
                      and any(0<t-u<650 and labels.get(n) in ('crash','ride','China','splash')
                              for u,n,_ in metals))
            selected.append(dict(ms=t,kind=kind,old=old,new=new,shell=paired,
                                 masked=masked,priority=score))
    return sorted(selected,key=lambda r:r['ms'])


def apply(rows,edits):
    result = set(map(tuple,rows))
    for edit in edits:
        if edit['old']:
            result.remove(tuple(edit['old']))
        if edit['new']:
            result.add(tuple(edit['new']))
    return sorted(result)


def _errors(target,actual):
    diff = envelope(actual)-envelope(target)
    colour = np.mean(abs(_db(actual+1e-10)-_db(target+1e-10)),axis=(1,2))
    return .55*abs(diff)+.45*colour


def _level_error(x,a,b):
    # Independent 25 ms filter bank guards against overfitting FFT frames.
    errors = []
    for band in ((2800,7500),(7500,16000)):
        filt = butter(3,band,fs=48000,btype='bandpass',output='sos')
        levels = []
        for track in (x,a,b):
            y = sosfilt(filt,track,axis=0)
            frames = y[:len(y)//1200*1200].reshape(-1,1200,2)
            levels.append(_db(np.mean(frames**2,axis=1)+1e-8))
        ref,old,new = levels
        errors.append(np.mean(abs(old-ref)-abs(new-ref)))
    return float(np.mean(errors))


def verify(source,base,trial,rows,edits):
    """Retain local changes only when the rendered transition also passes."""
    _aligned(rows,source,base,trial)
    result = base.copy()
    report = []
    end = 440
    last = -900
    for edit in edits:
        t = edit['ms']
        if t-last<900 or t<90 or (t+end)*48>len(base):
            raise ValueError('Unsafe edit bounds or overlap')
        last = t
        region = slice((t-20)*48,(t+end)*48)
        weight = np.ones((end+20)*48)
        weight[:960] = np.linspace(0,1,960)
        weight[-5760:] = np.linspace(1,0,5760)
        a = base[region]
        b = a+(trial[region]-a)*weight[:,None]
        target,old,new = map(profile,(source[region],a,b))
        delta = _errors(target,old)-_errors(target,new)
        attack = float(delta[2:10].mean())
        body = float(delta[10:26].mean())
        tail = float(delta[26:].mean())
        benefit = .45*attack+.4*body+.15*tail
        # A coincident shell alone is insufficient evidence of a new strike.
        ok = (benefit>.35 and min(attack,body)>-.22 and tail>-.35
              and np.max(abs(b))<1)
        if edit['kind'] in ('add','tail'):
            ok = ok and attack>.65 and body>.3
        if edit['kind']=='accent':
            ok = ok and attack>.45
        if edit['kind']=='add':
            # A single bright frame over a slow swell is not a new accent.
            pre = envelope(profile(source[(t-80)*48:t*48]))
            rise = envelope(target)[2:7]-np.median(pre)
            ok = ok and (np.median(rise)>3 or np.max(rise)>9)
        if edit.get('masked'):
            # Residual ringing can masquerade as an open hat on a shell hit.
            pre = envelope(profile(source[(t-80)*48:(t-20)*48]))
            ok = ok and np.median(envelope(target)[7:16])-np.median(pre)>3
        level_gain = _level_error(source[region],a,b)
        ok = ok and level_gain>0
        if ok:
            result[region] = b
        report.append(dict(edit,attack=attack,body=body,tail=tail,
                           benefit=benefit,level_gain=level_gain,accepted=bool(ok)))
    updated = apply(rows,[r for r in report if r['accepted']])
    validate(result,updated)
    return result,updated,report
