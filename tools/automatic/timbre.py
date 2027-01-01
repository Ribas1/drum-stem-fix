"""Offline phrase and hit matching for aligned stereo float buses at 48 kHz."""
import numpy as np
from scipy.signal import stft, istft

METAL = (3200,4500,6000,8000,10000,12000,14500,16500)
KICK = (35,65,95,145,215,350,650,1200,2400,4200)
SNARE = (110,175,250,375,600,1000,1700,2700,4200,6000)
TOM = (55,95,140,200,300,450,700,1100,1900,3300)
MS = np.array([[.5,.5],[.5,-.5]])
LONG = ((0,80),(120,320))
SHORT = ((0,60),(64,144))


def fingerprint(audio, times, bands=METAL, windows=LONG):
    """Absolute dB in mid and side by strike, phase, channel and band."""
    if (audio.ndim!=2 or audio.shape[1]!=2 or audio.dtype.kind!='f'
            or not len(times) or not np.isfinite(audio).all()):
        raise ValueError('Need finite stereo floats and at least one strike')
    out = []
    for lo,hi in windows:
        if min(times)+lo<0 or (max(times)+hi)*48>len(audio) or hi<=lo:
            raise ValueError('Window outside recording')
        blocks = np.stack([audio[(t+lo)*48:(t+hi)*48] for t in times])
        win = np.hanning(blocks.shape[1])
        y = (blocks @ MS)*win[None,:,None]
        size = max(4096,len(win))
        power = abs(np.fft.rfft(y,n=size,axis=1))**2/(size*(win@win))
        indices = np.searchsorted(np.fft.rfftfreq(size,1/48000),bands)
        out.append(np.stack([power[:,a:b].sum(1) for a,b in zip(indices,indices[1:])],-1))
    return 10*np.log10(1e-14+np.stack(out,1))


def features(db):
    energy = 10*np.log10(np.sum(10**(db/10),axis=2))
    shape = energy-energy.mean(-1,keepdims=True)
    width = db[:,:,1]-energy
    decay = energy[:,1]-energy[:,0]
    return shape,width,decay


def error(target, trial, stereo=True):
    """Per-hit mean absolute spectral error including sustain and stereo share."""
    weights = (.55,.25,.20) if stereo else (.75,0,.25)
    return sum(w*np.abs(a-b).reshape(len(a),-1).mean(1)
               for a,b,w in zip(features(target),features(trial),weights))


def learn(target, bus, rest, limit=4., stereo=False):
    """Estimate the target bus power after accounting for other drums."""
    if target.shape!=bus.shape or bus.shape!=rest.shape or len(bus)<2:
        raise ValueError('Need paired examples')
    desired = np.maximum(10**(target/10)-10**(rest/10),.12*10**(target/10))
    if stereo:
        delta = 10*np.log10(desired)-bus
    else:
        delta = 10*np.log10(desired.sum(2,keepdims=True)/(10**(bus/10)).sum(2,keepdims=True))
        delta = np.repeat(delta,2,axis=2)
    return np.clip(.85*np.median(delta,axis=0),-limit,limit)


def shape(audio,times,profile,bands=METAL,windows=LONG):
    """Smooth gain between attack and ringing without resetting at drum changes."""
    if (not len(times) or np.any(np.diff(times)<=0) or min(times)<0
            or max(times)*48>=len(audio) or len(audio)<2048
            or np.shape(profile)!=(2,2,len(bands)-1) or not np.isfinite(profile).all()):
        raise ValueError('Invalid times or profile')
    centres = np.sqrt(np.array(bands[1:])*bands[:-1])
    knots = [0,*centres,min(23999,bands[-1]*1.45),24000]
    t = np.asarray(times)
    attack = min(25,windows[0][1]/2)
    release = windows[1][0]
    n = 1024 if bands[0]>1000 else 2048
    out=[]
    for ch,y in enumerate((audio@MS).T):
        f,sec,z=stft(y,48000,nperseg=n,noverlap=3*n//4)
        ms=sec*1000
        dt=ms-t[np.clip(np.searchsorted(t,ms+8)-1,0,len(t)-1)]
        amount=np.minimum(np.clip((dt+8)/10,0,1),np.clip((release-dt)/(release-attack),0,1))
        curves=[np.interp(f,knots,[0,*row,0,0]) for row in profile[:,ch]]
        gain=curves[1][:,None]+(curves[0]-curves[1])[:,None]*amount
        if bands[0]<1000:
            gain*=np.interp(f,[0,2350,3150,24000],[1,1,0,0])[:,None]
        out.append(istft(z*10**(gain/20),48000,nperseg=n,noverlap=3*n//4)[1][:len(y)])
    return np.stack(out,1)@(2*MS)


def select_voice(source, fixed, candidates, times, train, current):
    """Rank complete buses on training strikes only. Return one voice per phrase."""
    reference=fingerprint(source,train)
    other=fingerprint(fixed,train)
    scores={}
    best=None
    for name,bus in candidates:
        if bus.shape!=fixed.shape or name in scores:
            raise ValueError('Misaligned or duplicate candidate')
        if np.max(abs(bus))<1e-7:
            continue
        profile=learn(reference,fingerprint(bus,train),other,9,True)
        if np.array_equal(source,bus+fixed):
            profile.fill(0)
        proposed=shape(bus,times,profile)
        if abs(proposed+fixed).max()>=1:
            continue
        raw=error(reference,fingerprint(bus+fixed,train)).mean()
        fit=error(reference,fingerprint(proposed+fixed,train)).mean()
        score=float(.2*raw+.8*fit)
        scores[name]=(float(raw),float(fit),score)
        if best is None or score<best[0]:
            best=(score,name,proposed,profile)
    if best is None or current not in scores:
        raise ValueError('Missing playable reference')
    return best[1:],scores


def follow_decay(source, fixed, metal, times):
    """Follow measured high-band sustain, leaving attacks and quiet gaps alone."""
    full=[t for t in times if (t+320)*48<=len(source)]
    def power(x):
        return (10**(fingerprint(x,full)/10)).sum((2,3))
    target=power(source)
    model=power(metal+fixed)
    share=power(metal)/(power(fixed)+power(metal))
    diff=10*np.log10(target/model)
    corrections=np.clip(diff[:,1]-diff[:,0],-3,3)*share.min(1)
    out=metal.copy()
    for i,(t,g) in enumerate(zip(full,corrections)):
        length=min(380,times[i+1]-t-10 if i+1<len(times) else 380)
        if length<320 or (length+t)*48>len(source):
            continue
        curve=np.interp(np.arange(length*48)/48,[0,75,124,300,length],[0,0,g,g,0])
        out[t*48:(t+length)*48]*=10**(curve[:,None]/20)
    return out


def match_group(source, baseline, bus, times, bands, stereo=False):
    """Learn a family profile, gate on middle examples and report the last third.

    Expects isolated strikes on a dedicated bus or an otherwise clear passage.
    Returns sparse replacement windows and independent final scores.
    """
    if baseline.shape!=source.shape or bus.shape!=source.shape:
        raise ValueError('Bus alignment')
    if len(times)<9:
        return [],dict(reason='sparse',count=len(times))
    if (min(times)<32 or (max(times)+176)*48>len(source)
            or np.any(np.diff(times)<208)):
        raise ValueError('Need separated and complete examples')
    n=len(times)//3
    fit=times[:-2*n]
    def fp(y,ts):
        return fingerprint(y,ts,bands,SHORT)
    rest=baseline-bus
    profile=learn(fp(source,fit),fp(bus,fit),fp(rest,fit),3.,stereo)
    fade=np.interp(np.arange(208*48)/48,[0,28,164,208],[0,1,1,0])[:,None]
    proposed=[]
    for t in times:
        s=slice((t-32)*48,(t+176)*48)
        result=shape(bus[s],[32],profile,bands,SHORT)
        proposed.append((s,baseline[s]+(result-bus[s])*fade))
    validation=times[-2*n:]
    ref=fp(source,validation)
    old=error(ref,fp(baseline,validation),stereo)
    y=np.concatenate([a for _,a in proposed[-2*n:]])
    new=error(ref,fp(y,[32+208*j for j in range(2*n)]),stereo)
    ok=bool(new[:n].mean()+.04<old[:n].mean() and
            np.median(old[:n]-new[:n])>0 and
            all(np.isfinite(a).all() and abs(a).max()<.999 for _,a in proposed))
    return proposed if ok else [],dict(count=len(times),test=n,accepted=ok,
            profile=profile.tolist(),before=float(old[n:].mean()),
            after=float(new[n:].mean()),wins=int((new[n:]<old[n:]).sum()))


def match_recording(source,baseline,shell,rows,labels,protected=()):
    """Apply validated local profiles. No MIDI edits or shell pitch changes."""
    from .cymbal_context import SHELL
    from .recovery import validate
    validate(source,rows)
    if source.shape!=baseline.shape or source.shape!=shell.shape:
        raise ValueError('Unaligned buses')
    result=baseline.copy()
    report={}
    for is_shell in (True,False):
        bus=shell if is_shell else baseline-shell
        events=sorted((t,n) for t,n,_ in rows if (n in SHELL)==is_shell)
        groups={}
        last=-300
        for i,(t,n) in enumerate(events):
            if (t<32 or (t+176)*48>len(bus) or t-last<208 or
                    (i and t-events[i-1][0]<80) or
                    (i+1<len(events) and events[i+1][0]-t<176) or
                    any(t-32<=b and t+176>a for a,b in protected)):
                continue
            if is_shell:
                family={36:'kick',38:'snare',41:'tom41',43:'tom43',45:'tom45',
                        47:'tom47',48:'tom48',50:'tom50'}.get(n)
            else:
                family=labels.get(n)
            if not family:
                continue
            groups.setdefault(family,[]).append(t)
            last=t
        for name,times in groups.items():
            bands=({'kick':KICK,'snare':SNARE}.get(name,TOM) if is_shell else METAL)
            changes,stats=match_group(source,baseline,bus,times,bands,not is_shell)
            if changes and stats['after']>=stats['before']:
                stats.update(accepted=False,reason='later regression')
                changes=[]
            for s,y in changes:
                result[s]+=y-baseline[s]
            report[name]=dict(stats,times=times)
    if not np.isfinite(result).all() or abs(result).max()>=1:
        raise ValueError('Clipped or nonfinite composite')
    for name,row in report.items():
        if 'test' not in row:
            continue
        bands={'kick':KICK,'snare':SNARE}.get(name,TOM if name.startswith('tom') else METAL)
        test=row['times'][-row['test']:]
        a,b=[fingerprint(x,test,bands,SHORT) for x in (source,result)]
        row['combined']=float(error(a,b,bands==METAL).mean())
    return result,report


def tom_audit(source,baseline,rows):
    '''Inspect all mapped toms, including fills. Do not edit overlapping strikes.'''
    from .cymbal_context import SHELL
    result=[]
    for t,n,_ in rows:
        if n not in (41,43,45,47,48,50) or (t+144)*48>len(source):
            continue
        overlap=any(j in SHELL and (u,j)!=(t,n) and -80<u-t<144 for u,j,_ in rows)
        ref,y=[fingerprint(x,[t],TOM,SHORT) for x in (source,baseline)]
        result.append(dict(time=t,note=n,overlap=overlap,
                           error=float(error(ref,y,False)[0])))
    return result
