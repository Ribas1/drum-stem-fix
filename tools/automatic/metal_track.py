"""Source-evidenced cymbal tracks for 48 kHz stereo offline transcription."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d
from .cymbal_context import SHELL
from .recovery import validate


def envelope(x):
    z=sosfiltfilt(butter(3,(5800,15500),fs=48000,btype='bandpass',output='sos'),x,axis=0)
    z=z[:len(z)//48*48]
    return np.array([10*np.log10(1e-12+np.maximum(0,uniform_filter1d(
        np.mean(y.reshape(-1,48)**2,axis=1),9))) for y in [z.mean(1),(z[:,0]-z[:,1])/2]])


def chains(rows):
    # Collapse simultaneous labels for pulse estimation, keeping all original
    # events for the separate layer decision.
    clusters=[]
    for r in sorted(tuple(r) for r in rows if r[1] not in SHELL):
        if not clusters or r[0]-clusters[-1][0][0]>54:
            clusters.append([])
        clusters[-1].append(r)
    times=np.array([g[0][0] for g in clusters])
    pool=[]
    for i,t in enumerate(times):
        for j in range(i+1,min(i+5,len(times))):
            step=times[j]-t
            if not 200<=step<=1100:
                continue
            ids=[i,j]
            slots=[0,1]
            gap=False
            for tick in range(2,33):
                aim=t+step*tick
                h=np.searchsorted(times,aim)
                idx=min([q for q in (h-1,h) if 0<=q<len(times)],key=lambda q:abs(times[q]-aim))
                if abs(times[idx]-aim)>max(40,.095*step):
                    if gap:
                        break
                    gap=True
                    continue
                gap=False
                slots.append(tick)
                ids.append(idx)
                step=(times[idx]-t)/tick
            if len(ids)<5 or len(ids)<.78*(slots[-1]+1):
                continue
            period,start=np.polyfit(slots,times[ids],1)
            err=np.median(abs(times[ids]-start-period*np.array(slots)))
            if err<=max(16,.05*period):
                pool.append((len(ids)-err/80,float(start),float(period),slots,ids))
    busy=set()
    for _,start,period,slots,ids in sorted(pool,reverse=True):
        if busy.intersection(ids):
            continue
        busy.update(ids)
        yield start,period,{s:clusters[i] for s,i in zip(slots,ids)}


def evidence(a,t,step):
    if t<65 or t+step*.85>=a.shape[1]:
        return
    z=a[:,t-55:t+int(step*.82)]
    peak=z[:,45:115].max(1)
    rise=peak-np.percentile(z[:,:40],20,axis=1)
    early=np.median(z[:,85:155],axis=1)
    sustain=np.median(z[:,155:],axis=1)
    return np.array([*peak,*rise,*early,*sustain])


def voice(source,times,bank,families,prior):
    """Rank playable articulations on a shared attack and decay signature."""
    from .timbre import fingerprint,features
    def describe(z,ts):
        fp=fingerprint(z,ts,windows=((6,72),(90,175)))
        shape,width,decay=features(fp)
        return np.median(np.column_stack([shape.reshape(len(ts),-1),
                          .35*width.reshape(len(ts),-1),.6*decay]),axis=0)
    target=describe(source,times)
    rank=[]
    for note,signature in bank.items():
        score=np.mean(np.abs(target-signature))
        if families[note]!=prior:
            score+=1.35
        rank.append((float(score),int(note)))
    return min(rank)


def signatures(samples):
    from .timbre import fingerprint,features
    bank={}
    for n,z in samples.items():
        if np.max(abs(z))<1e-5:
            continue
        shape,width,decay=features(fingerprint(z,[0],windows=((6,72),(90,175))))
        bank[n]=np.r_[shape.flatten(),.35*width.flatten(),.6*decay.flatten()]
    return bank


def proposals(source,rows,bank,families,preserved=(),*,analysis=None):
    validate(source,rows)
    if not bank:
        return []
    a=envelope(source) if analysis is None else analysis
    metal=sorted(tuple(r) for r in rows if r[1] not in SHELL)
    shells=sorted(t for t,n,_ in rows if n in SHELL)
    floor=np.percentile(a[1],80)
    taken=set()
    out=[]
    for start,period,seq in chains(rows):
        if period<275:
            continue
        # Resolve half-speed aliases when the intermediate hits have
        # comparable sustained stereo energy.
        if period>=560:
            half=[]
            for i,g in seq.items():
                u=round(start+(i+.5)*period)
                h=[r for r in metal if abs(r[0]-u)<45]
                f=evidence(a,u,period/2)
                half.append(bool(h and f is not None and f[7]>floor-7 and f[4]>floor-2))
            if np.mean(half)>.55:
                period/=2
                seq={2*i:g for i,g in seq.items()}
        ticks={}
        for i in range(-4,max(seq)+3):
            t=round(start+period*i)
            if t<90 or t+max(period,450)>=a.shape[1]:
                continue
            near=[r for r in metal if abs(r[0]-t)<=min(65,period*.17)]
            f=evidence(a,t,period)
            if f is None:
                continue
            # A real rise with continuing side energy is required in a gap.
            strong=(f[1]>floor-6 and f[3]>=3 and f[5]>floor-8 and
                    f[7]>floor-10 and f[2]>=3)
            if not near:
                if not strong:
                    continue
                q=a[1,t-28:t+44]
                onset=int(np.argmax(q[12:]-q[:-12]))-22
                if any(abs(u-t-onset)<30 for u in shells) and f[3]<6:
                    continue
                t+=int(np.clip(onset,-18,18))
            if f[7]<floor-12 or f[4]<floor-10:
                continue
            ticks[i]=(t,near,f)
        # Split on unsupported gaps and spectral changes in the sustain.
        groups=[]
        for i,(t,g,f) in ticks.items():
            if not groups or i!=groups[-1][-1]+1 or abs(f[7]-ticks[groups[-1][-1]][2][7])>9:
                groups.append([])
            groups[-1].append(i)
        for group in groups:
            if len(group)<5:
                continue
            points=[ticks[i] for i in group]
            stamps=[t for t,g,f in points]
            if any(stamps[0]-250<=t<=stamps[-1]+500 for t in preserved):
                continue
            old=[r for _,g,_ in points for r in g]
            if not old or taken.intersection(old) or sum(bool(g) for _,g,_ in points)<.68*len(points):
                continue
            counts={name:sum(any(families.get(n)==name for _,n,v in g) for _,g,f in points)
                    for name in ('crash','ride','China')}
            prior=max(counts,key=counts.get)
            med=np.median([f for t,g,f in points],axis=0)
            if counts[prior]<2 or med[7]<floor-7 or med[4]-med[6]>8:
                continue
            if any(v for key,v in counts.items() if key!=prior):
                continue
            score,note=voice(source,stamps,bank,families,prior)
            if families[note]!=prior:
                continue
            # A second articulation separated in time may be intentional.
            if any(g and g[-1][0]-g[0][0]>55 for _,g,f in points):
                continue
            level=np.median([v for t,n,v in old if families.get(n)==prior])
            new=[]
            for t,g,f in points:
                vel=int(np.clip(round(level+2*(f[5]-med[5])),55,120))
                pos=min(g,key=lambda r:abs(t-r[0]))[0] if g else t
                new.append([pos,note,vel])
            if any(abs(t-u)<85 for t,_,_ in new for u,n,v in metal if (u,n,v) not in old):
                continue
            # In a masked transition the centred stick can precede a
            # second treble rise. Follow it backwards only to an existing
            # metal anchor. Never extrapolate through silent beats.
            lead=[]
            if group[0]==0 and len(points)>=7 and prior=='crash':
                for offset in range(1,7):
                    expected=round(start-offset*period)
                    if expected<120 or any(abs(u-expected)<250 for u in preserved):
                        break
                    nearby=[u for u in shells if abs(u-expected)<min(65,.16*period)]
                    if not nearby:
                        break
                    u=min(nearby,key=lambda u:abs(u-expected))
                    layer=[r for r in metal if abs(r[0]-u)<=55]
                    if any(r in taken for r in layer):
                        break
                    mid,side=a[:,u:u+145]
                    rise=mid[32:75].max()-mid[12:32].min()
                    spread=side[45:115].max()-side[0:32].min()
                    if rise<5 or spread<6 or mid[32:75].max()<med[0]-16:
                        break
                    vel=int(np.clip(level+1.6*(np.median(mid[38:90])-med[4]),45,115))
                    lead.append(([int(u),note,vel],layer))
                    if layer:
                        if len(lead)>=2 and all(families.get(n,'').endswith('hat') for _,n,_ in layer):
                            new=[r for r,_ in reversed(lead)]+new
                            old=layer+old
                        break
            taken.update(old)
            out.append(dict(old=[list(r) for r in old],new=new,period=period,
                            voice=prior,score=score,added=[t for t,n,v in new if not any(abs(t-u)<=65 for u,_,_ in old)]))
    return sorted(out,key=lambda item:item['new'][0][0])


def apply(rows,plans):
    remove={tuple(r) for p in plans for r in p['old']}
    return sorted([list(r) for r in rows if tuple(r) not in remove]+
                  [r for p in plans for r in p['new']])


def verify(source,base,bed,variants,plans):
    """Compare rendered options without replacing the kick/snare contribution.

    base is the full control. bed and variants contain all other voices.
    Variants hold (bed audio, MIDI notes per phrase) at the same gain.
    """
    from . import timbre as tm
    if any(x.shape!=source.shape or x.dtype.kind!='f' or not np.isfinite(x).all()
           for x in [source,base,bed,*[v[0] for v in variants.values()]]):
        raise ValueError('Aligned stereo float bounces required')
    result=base.copy()
    report=[]
    chosen=[]
    hp=butter(3,1850,btype='highpass',fs=48000,output='sos')
    for j,h in enumerate(plans):
        stamps=[t for t,n,v in h['new']]
        a=min(stamps[0],h['old'][0][0])-55
        b=min(len(source)//48,stamps[-1]+400)
        if j+1<len(plans):
            b=min(b,plans[j+1]['new'][0][0]-60)
        if a<0 or b<stamps[-1]+225:
            continue
        sl=slice(a*48,b*48)
        ts=[t-a for t in stamps]
        raw=source[sl]
        control=base[sl]
        other=control-bed[sl]
        axis=np.arange(len(raw))/48
        ramp=np.interp(axis,[0,45,b-a-120,b-a],[0,1,1,0])[:,None]
        def describe(x):
            return tm.fingerprint(x,ts,windows=((6,66),(95,210)))
        target=describe(raw)
        def loss(y):
            obs=describe(y)
            return .55*tm.error(target,obs)+.45*np.abs(target-obs).mean((1,2,3))
        original=loss(control)
        gaps=np.isin(stamps,h['added'])
        def rank(values):
            # Score detected gaps as a separate task, so numerous existing
            # strokes cannot swamp the missing-attack comparison.
            return .5*(values.mean()+values[gaps].mean()) if gaps.any() else values.mean()
        best=rank(original)
        scores={}
        check=original
        name='keep'
        audio=control
        # Reserve alternate strikes for checking the phrase-wide EQ.
        train=ts[::2]
        ref=tm.fingerprint(raw,train,windows=((0,65),(90,210)))
        rest=tm.fingerprint(other,train,windows=((0,65),(90,210)))
        for tag,(bus,notes) in {"tone":(bed,None),**variants}.items():
            z=bus[sl]
            fp=tm.fingerprint(z,train,windows=((0,65),(90,210)))
            profile=tm.learn(ref,fp,rest,limit=9.,stereo=True)
            fixed=tm.shape(z,ts,profile,windows=((0,65),(90,210)))
            fixed=follow(raw,other,fixed)
            y=control+ramp*sosfiltfilt(hp,fixed-bed[sl],axis=0)
            score=loss(y)
            scores[tag]=[float(score.mean()),float(rank(score))]
            if (np.max(abs(y))>=.999 or rank(score)>=best-.08 or
                    score.mean()>=original.mean() or
                    score[1::2].mean()>=original[1::2].mean() or
                    max(score-original)>3.5):
                continue
            best,check,audio,name=rank(score),score,y,tag
        if name not in ('keep','tone'):
            note=variants[name][1][j]
            chosen.append(dict(h,new=[[t,note,v] for t,n,v in h['new']]))
        result[sl]=audio
        report.append(dict(index=j,decision=name,start=a,end=b,scores=scores,
                           before=original.tolist(),after=check.tolist()))
    return result,chosen,report


def follow(source,other,metal):
    """Match the local stereo envelope without boosting the backing or shells."""
    from .timbre import MS
    from scipy.ndimage import gaussian_filter1d
    filt=butter(2,3400,btype='highpass',fs=48000,output='sos')
    def energy(x):
        z=sosfiltfilt(filt,x@MS,axis=0)
        return gaussian_filter1d(np.mean(z.reshape(-1,48,2)**2,axis=1),14,axis=0)
    target=energy(source)
    shell=energy(other)
    power=energy(metal)
    desired=np.maximum(target-shell,.012*target)
    gain=np.clip(10*np.log10((desired+1e-10)/(power+1e-10)),-18,5)
    gain=gaussian_filter1d(gain,9,axis=0)
    scale=np.array([np.interp(np.arange(len(source))/48,np.arange(len(g)),g)
                    for g in gain.T]).T
    return ((metal@MS)*10**(scale/20))@(2*MS)
