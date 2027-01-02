"""Full-phrase cymbal voice comparison, aligned stereo 48 kHz float buses."""
from collections import Counter
import numpy as np
from scipy.fft import rfft
from .cymbal_context import SHELL
from . import timbre as tm


def sections(rows, spans, limit, preserved=()):
    """Keep earlier phrase boundaries and partition intervening runs."""
    metal=sorted((int(t),int(n),int(v)) for t,n,v in rows if n not in SHELL)
    bounds=sorted({0,limit,*[int(t) for a,b in spans for t in (a,b)]})
    if bounds[0]!=0 or bounds[-1]!=limit:
        raise ValueError('Phrase outside recording')
    out=[]
    for lo,hi in zip(bounds,bounds[1:]):
        runs=[]
        for t,n,v in metal:
            if not lo<=t<hi:
                continue
            if (not runs or t-runs[-1][-1][0]>1750 or
                (t-runs[-1][0][0]>14000 and (lo,hi) not in spans and t-runs[-1][-1][0]>350)):
                runs.append([])
            runs[-1].append((t,n,v))
        for i,r in enumerate(runs):
            a=max(lo,r[0][0]-60)
            b=min(hi,r[-1][0]+900)
            if i+1<len(runs):
                b=min(b,runs[i+1][0][0]-60)
            if len(set(t for t,n,v in r))<3 or any(a-150<=t<b+150 for t in preserved):
                continue
            # A trailing onset may belong to the following phrase. Leave
            # any incomplete tail unedited without discarding earlier hits.
            r=[item for item in r if item[0]+160<=b]
            if len({t for t,n,v in r})>=3:
                out.append((a,b,r))
    return out


def render_samples(layer,rows,length):
    """Sum complete ringing samples at the existing times and velocities."""
    y=np.zeros((length,2),dtype='f')
    for t,n,v in rows:
        key=min(layer,key=lambda j:abs(j-v))
        z=layer[key]
        start=t*48
        end=min(length,start+len(z))
        if start<0 or start>=length:
            raise ValueError('Invalid event time')
        y[start:end]+=z[:end-start]*(v/key)
    return y


def spectrum(x,times):
    # Every strike contributes a sequence of attack, body and tail frames.
    offsets=np.array([0,24,64,112,175,250,340])
    starts=np.minimum((np.asarray(times)[:,None]+offsets)*48,len(x)-1152)
    if starts.min()<0:
        raise ValueError('Incomplete phrase')
    blocks=np.lib.stride_tricks.sliding_window_view(x,1152,axis=0)[starts]
    mid=(blocks[:,:,0]+blocks[:,:,1])*.5
    side=(blocks[:,:,0]-blocks[:,:,1])*.5
    z=rfft(np.stack((mid,side),axis=2)*np.hanning(1152).astype('f'),axis=-1)
    bands=np.round(np.array(tm.METAL)*1152/48000).astype(int)
    power=np.add.reduceat(abs(z)**2,bands,axis=-1)[...,:-1]/497664
    return 10*np.log10(1e-12+power)


def error(ref,est):
    """Per-strike colour, spatial spread, decay and level error."""
    def parts(v):
        total=10*np.log10(np.sum(10**(v/10),axis=2))
        return (total-total.mean(-1,keepdims=True),v[:,:,1]-total,
                total[:,2:]-total[:,:2].mean(1,keepdims=True),total)
    return sum(weight*np.abs(a-b).mean((1,2))
               for weight,a,b in zip((.43,.19,.23,.15),parts(ref),parts(est)))


def rank(source, fixed, rows, bank, labels):
    """Score each playable voice with the same performance and accompaniment."""
    times=[t for t,n,v in rows]
    target=spectrum(source,times)
    other=spectrum(fixed,times)
    prior=Counter(labels[n] for _,n,_ in rows).most_common(1)[0][0]
    result=[]
    for note,layer in bank.items():
        if note in SHELL or not layer:
            continue
        bus=render_samples(layer,rows,len(source))
        sig=spectrum(bus,times)
        if sig.max()<-100:
            continue
        # Calibrate one level for the phrase. Estimate a bounded shared
        # stereo EQ on alternate hits, then check on the remaining hits.
        desired=np.maximum(10**(target/10)-10**(other/10),.12*10**(target/10))
        delta=10*np.log10(desired)-sig
        level=float(np.clip(np.median(delta[::2,:4]),-9,9))
        curve=np.clip(np.median(delta[::2]-level,axis=(0,1)),-6,6)
        raw=spectrum(fixed+bus*10**(level/20),times)
        predicted=10*np.log10(10**(other/10)+10**((sig+level+curve)/10))
        fit=error(target,predicted)
        score=.35*error(target,raw).mean()+.45*fit.mean()+.20*fit[1::2].mean() if len(times)>1 else error(target,raw).mean()
        # Rank across families. The default mapping preserves the family.
        if labels[note]!=prior:
            score+=.28 if 'hat' in labels[note] and 'hat' in prior else .65
        result.append((float(score),int(note)))
    return sorted(result)


def plan(source,shell,rows,spans,bank,labels,preserved=()):
    from .recovery import validate
    validate(source,rows)
    if shell.shape!=source.shape or not np.isfinite(shell).all():
        raise ValueError('Invalid shell bus')
    plans=[]
    for a,b,members in sections(rows,spans,len(source)//48,preserved):
        sl=slice(a*48,b*48)
        local=[(t-a,n,v) for t,n,v in members]
        parts={}
        for n in {n for t,n,v in local}:
            parts[n]=render_samples(bank[n],[r for r in local if r[1]==n],len(source[sl]))
        choices={}
        for n,count in Counter(n for t,n,v in local).most_common():
            if count<3:
                continue
            fixed=shell[sl].copy()
            for j,z in parts.items():
                if j!=n:
                    fixed+=z
            scores=rank(source[sl],fixed,[r for r in local if r[1]==n],bank,labels)
            choices[n]=scores
        plans.append(dict(start=a,end=b,rows=members,choices=choices))
    return plans


def mapping(h,labels,variant,common=None):
    """Keep simultaneous parts distinct, even if they prefer the same voice."""
    used={n for t,n,v in h['rows']}
    remap={}
    for key,scores in h['choices'].items():
        n=int(key)
        free=[j for _,j in scores if j not in used and j not in remap.values()]
        same=[j for j in free if labels[j]==labels[n]]
        compatible=[j for j in free if ('hat' in labels[j])==('hat' in labels[n])]
        if variant=='common':
            j=common[labels[n]]
            picks=[j] if j in free else []
        elif variant=='family':
            picks=same
        elif variant=='contrast':
            picks=[j for j in compatible if labels[j]!=labels[n]]
        elif variant=='alternate':
            picks=same[1:]
        else:
            raise ValueError('Unknown variant')
        if picks:
            remap[n]=picks[0]
    return remap


def assign(rows,plans,labels,variants):
    if len(variants)!=len(plans):
        raise ValueError('One decision per phrase required')
    changes={}
    common=common_map(rows,labels)
    for h,tag in zip(plans,variants):
        if tag in ('keep','control'):
            continue
        replace=mapping(h,labels,tag,common)
        for t,n,v in h['rows']:
            changes[t,n]=replace.get(n,n)
    out=sorted([[int(t),int(changes.get((t,n),n)),int(v)] for t,n,v in rows])
    if len({(t,n) for t,n,v in out})!=len(rows):
        raise ValueError('Layer collision')
    return out


def common_map(rows,labels):
    counts=Counter(n for _,n,_ in rows if n not in SHELL)
    return {f:max((n for n in counts if labels[n]==f),key=counts.get)
            for f in {labels[n] for n in counts}}


def _frames(x):
    from scipy.signal import stft
    return stft((x@tm.MS.astype('f')).T,48000,nperseg=1024,noverlap=768)[2]


def _power(z):
    from scipy.ndimage import gaussian_filter1d
    edges=np.array([1800,2700,*tm.METAL,19600])
    bins=np.ceil(edges*1024/48000).astype(int)
    bands=np.add.reduceat(abs(z)**2,bins,axis=1)[:,:-1]
    return gaussian_filter1d(bands,3,axis=-1),bins


def _match(z,desired):
    """Learn a common spectral profile and bounded local decay corrections."""
    from scipy.signal import istft
    from scipy.ndimage import gaussian_filter1d
    power,bins=_power(z)
    delta=10*np.log10((desired+1e-11)/(power+1e-11))
    profile=np.median(np.clip(delta,-12,10),axis=-1,keepdims=True)
    gain=np.clip(profile+.82*gaussian_filter1d(delta-profile,2,axis=-1),-19,10)
    centers=np.r_[0,(bins[1:]+bins[:-1])/2,512]
    which=np.searchsorted(centers,np.arange(513),side='right').clip(1,len(centers)-1)
    alpha=((np.arange(513)-centers[which-1])/(centers[which]-centers[which-1])).astype('f')
    curves=np.pad(gain,((0,0),(1,1),(0,0)))
    interp=curves[:,which-1]*(1-alpha[:,None])+curves[:,which]*alpha[:,None]
    return istft(z*10**(interp/20),48000,nperseg=1024,noverlap=768)[1].T@tm.MS.astype('f')*2


def select(source,base,fixed,rows,plans,labels,buses):
    """Compare actual kit bounces at the same timestamps. No onset rewards."""
    from scipy.signal import butter,sosfiltfilt
    from .recovery import validate
    validate(source,rows)
    if any(x.shape!=source.shape or x.dtype.kind!='f' or not np.isfinite(x).all()
           for x in [base,fixed,*buses.values()]):
        raise ValueError('Aligned stereo float tracks required')
    result=base.copy()
    hp=butter(4,2250,fs=48000,btype='highpass',output='sos')
    report=[]
    previous=0
    common=common_map(rows,labels)
    for h in plans:
        a,b=h['start'],h['end']
        if a<previous or b<=a or b*48>len(source):
            raise ValueError('Invalid phrase boundaries')
        previous=b
        sl=slice(a*48,b*48)
        times=sorted({t-a for t,n,v in h['rows']})
        original=source[sl]
        start=base[sl]
        keep=fixed[sl]
        bed=start-keep
        wanted,_=_power(_frames(original))
        other,_=_power(_frames(keep))
        desired=np.maximum(wanted-other,.018*wanted)
        ref=spectrum(original,times)
        reference=tm.fingerprint(original,times,windows=((0,65),(85,155)))
        def loss(y):
            # Two complementary resolutions. The short frames retain the
            # stick attack and the longer windows resolve frequency detail.
            return .55*error(ref,spectrum(y,times))+.45*tm.error(
                reference,tm.fingerprint(y,times,windows=((0,65),(85,155))))
        before=loss(start)
        best=before.mean()
        name='keep'
        scores={'keep':float(best)}
        chosen=start
        axis=np.arange(len(start))/48
        ramp=np.interp(axis,[0,min(45,times[0]),b-a-75,b-a],[0,1,1,0])
        for t,n,v in rows:
            if n in SHELL and n not in (36,38) and a-180<t<b+20:
                ramp*=np.interp(axis-(t-a),[-20,-5,65,155],[1,0,0,1])
        for tag,bus in buses.items():
            if tag!='control' and not mapping(h,labels,tag,common):
                continue
            raw=bus[sl]
            shaped=_match(_frames(raw),desired)[:len(start)]
            y=start+ramp[:,None]*sosfiltfilt(hp,shaped-bed,axis=0)
            fit=loss(y)
            scores[tag]=float(fit.mean())
            if (np.max(abs(y))>=.999 or fit.mean()>=best-.045 or
                    fit[1::2].mean()>=before[1::2].mean() or
                    np.max(fit-before)>3):
                continue
            chosen=y
            best=fit.mean()
            name=tag
        result[sl]=chosen
        report.append(dict(start=a,end=b,choice=name,scores=scores,
                           strikes=len(times),after=float(best)))
    final=assign(rows,plans,labels,[h['choice'] for h in report])
    validate(source,final)
    return result,final,report
