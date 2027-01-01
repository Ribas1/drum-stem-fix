"""Offline pass on aligned stereo 48 kHz audio, integer milliseconds."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d
from .cymbal_context import SHELL
from . import timbre as tm, phase_match as pm

def envelopes(x):
    levels = []
    for lo,hi in [(35,100),(155,310),(800,2800),(6300,15000)]:
        y=sosfiltfilt(butter(3,(lo,hi),btype='bandpass',fs=48000,output='sos'),x,axis=0)
        power=np.mean(y[:len(y)//96*96].reshape(-1,192)**2,axis=1)
        levels.append(10*np.log10(1e-12+np.maximum(0,uniform_filter1d(power,6))))
    return np.array(levels)


def strike(env,t,band):
    i=t//2
    z=env[band,i-32:i+42]
    floor=np.median(z[:17])
    peak=z[25:53].max()
    above=np.flatnonzero(z[20:53]>max(peak-9,floor+4))
    return (int(above[0]-12)*2 if len(above) else None,
            float(peak),float(peak-floor))

def allowed(t,limit,protected):
    return 80<=t<=limit-280 and not any(t-80<=b and t+280>=a for a,b in protected)


def audit(rows,labels,evidence,ref,base,protected=()):
    """Flag ambiguous strikes separately. A band rise alone is insufficient."""
    report=[]
    for item in evidence:
        t=item['ms']
        if not allowed(t,2*ref.shape[1],protected):
            continue
        for name,j in [('kick',0),('snare',1),('crash',3)]:
            s=item['scores'].get(name,0.)
            present=name in item['mapped']
            a,peak,rise=strike(ref,t,j)
            b,other,growth=strike(base,t,j)
            if not present and s>=.25 and a is not None and rise>=7 and peak-other>=4:
                attack=strike(ref,t,2)[2]
                tag='possible layer' if j==3 and item['mapped'] else 'possible omission'
                report.append((t,name,tag,bool(attack>=8 and s>.45 and peak>-32)))
            elif present and j<2 and s<.08 and rise<4 and growth>10 and other-peak>7:
                report.append((t,name,'possible extra',False))
    unique=[]
    for row in sorted(report):
        if not any(row[1:3]==r[1:3] and abs(row[0]-r[0])<35 for r in unique):
            unique.append(row)
    return unique


def loss(ref,y,kind):
    bands={'kick':tm.KICK,'snare':tm.SNARE,'tom':tm.TOM,'metal':tm.METAL}[kind]
    def fp(x):
        return tm.fingerprint(x,[80],bands,((2,54),(76,160),(162,200)))
    a,b=fp(ref),fp(y)
    x,w,_=tm.features(a)
    z,q,_=tm.features(b)
    score=np.abs(x-z).mean()
    if kind=='metal':
        score=.75*score+.25*np.abs(w-q).mean()
    def levels(f):
        return 10*np.log10((10**(f[0]/10)).sum((1,2)))
    delta=levels(a)-levels(b)
    return float(.8*score+.2*np.mean(abs(np.diff(delta)))),float(abs(delta).mean())


def band(y,lo,hi):
    return sosfiltfilt(butter(3,(lo,hi),btype='bandpass',fs=48000,output='sos'),y,axis=0)


def phase_edit(ref,current,kind,until,mask=None,prior=None):
    """Correct timbre and intensity independently without moving the transient."""
    metal=kind=='metal'
    bands=tm.METAL if metal else pm.LOW
    a,b=[pm.powers(x,[80],bands)[0] for x in (ref,current)]
    if not metal:
        a,b=[x.sum(1,keepdims=True) for x in (a,b)]
    db=10*np.log10(a/b)
    db-=.65*np.median(db,axis=(1,2),keepdims=True)
    if prior is not None:
        db=.7*db+.3*prior
    gain=np.clip(db*.6,-2.5,2.5)
    if not metal:
        gain=np.repeat(gain,2,axis=1)
    if mask is not None:
        gain*=mask[:,None,:]
    # pm.modify uses a 30 ms pre-roll.
    out=current.copy()
    s=slice(50*48,260*48)
    out[s]+=pm.modify(current[s],gain,bands,min(178,until))
    return out


def shell_edit(ref,y,kind,t,a,b,end):
    j=int(kind=='snare')
    x=phase_edit(ref,y,kind,end)
    if not j:
        # Keep the beater transient intact while correcting the low body.
        x=y+sosfiltfilt(butter(4,680,btype='lowpass',fs=48000,output='sos'),x-y,axis=0)
    lead,peak,rise=strike(a,t,j)
    prev,other,growth=strike(b,t,j)
    if lead is None or prev is None or min(rise,growth)<6:
        return x
    # Compare upper transient independently. A later low peak need not mean
    # a late beat. Keep the high-frequency click and all note times fixed.
    offset=lead-prev
    ms=np.arange(len(y))/48-80
    fade=np.interp(ms,[-18,-3,end-26,end],[0,1,1,0])[:,None]
    lo,hi=(155,310) if j else (35,100)
    z=band(x,115,390) if j else sosfiltfilt(
        butter(4,135,btype='lowpass',fs=48000,output='sos'),x,axis=0)
    # Delay only the low body when two independent attacks are already aligned.
    shift=0
    click=[strike(e,t,2)[0] for e in (a,b)]
    if not j and 6<=offset<=26 and min(rise,growth)>9 and (
            None in click or abs(click[0]-click[1])<=8):
        shift=min(18,offset)*48
    delayed=np.roll(z,shift,axis=0)
    y0=x+fade*(delayed-z)
    def local(q):
        p=band(q,lo,hi).reshape(-1,192)
        power=uniform_filter1d(np.mean(p*p,axis=1),6)
        return strike((10*np.log10(1e-12+np.maximum(0,power)))[None,:],80,0)
    _,model,_=local(y0)
    trim=np.clip(.85*(peak-model),-2.5,2.4)
    option=y0+fade*delayed*(10**(trim/20)-1)
    onset,level,_=local(option)
    if abs(level-peak)>.15 and shift:
        trim=np.clip(trim+peak-level,-2.5,2.4)
        option=y0+fade*delayed*(10**(trim/20)-1)
        onset,level,_=local(option)
    if (onset is None or abs(onset-lead)>abs(offset)+2 or
            abs(level-peak)>abs(peak-other)+.25):
        return y
    return option


def balance_overlap(ref,y,mask,competitors,end):
    """Treat shared low energy as a blend. Avoid adding absent frequencies."""
    weights=np.sqrt(mask)
    if 36 in competitors:
        # A weak source kick can produce an almost empty tom mask.
        # Limit only excess bass and preserve click and upper harmonics.
        z=band(y,32,90)
        r=band(ref,32,90)
        win=slice(80*48,(80+min(end,110))*48)
        delta=20*np.log10((np.linalg.norm(r[win])+1e-9)/(np.linalg.norm(z[win])+1e-9))
        if delta < -4:
            ms=np.arange(len(y))/48-80
            fade=np.interp(ms,[-12,6,end-28,end],[0,1,1,0])
            y=y+z*fade[:,None]*(10**(max(-5,delta*.55)/20)-1)
    return phase_edit(ref,y,'tom',end,weights)


def cymbal_context(source,ts):
    """Find runs using the beat spacing, independently of assigned articulation."""
    result={}
    if len(ts)<3:
        return result
    for i,t in enumerate(ts):
        run=ts[max(0,i-2):i+3]
        gaps=np.diff(run)
        step=np.median(gaps)
        if len(run)>=3 and 90<=step<=1400 and np.max(abs(gaps-step))<=.12*step:
            result[t]=run
    return result


def refine(source,base,rows,labels,bank,protected,prior_toms,ref_env,base_env):
    from .recovery import validate
    validate(source,rows)
    validate(base,[])
    if source.shape!=base.shape or ref_env.shape!=base_env.shape or ref_env.shape!=(4,len(base)//96):
        raise ValueError('Alignment mismatch')
    if any(a<0 or a>b for a,b in protected):
        raise ValueError('Invalid lock')
    out=base.copy()
    nms=len(source)//48
    active=[(t,n) for t,n,v in rows if allowed(t,nms,protected)]
    shell=sorted((t,n) for t,n,v in rows if n in SHELL)
    toms=[t for t,n in shell if n in pm.TOMS]
    events=[]
    for t,n in sorted(active):
        if n not in pm.TOMS and n not in (36,38):
            continue
        kind={36:'kick',38:'snare'}.get(n,'tom')
        if kind=='tom' and t in prior_toms:
            continue
        nearby=[(u,j) for u,j in shell if -155<u-t<215 and (u,j)!=(t,n)]
        if kind!='tom' and (any(abs(t-u)<240 for u in toms) or any(abs(t-u)<64 for u,j in nearby)):
            continue
        end=min([175]+[u-t-15 for u,j in nearby if u-t>40])
        if end<72:
            continue
        s=slice((t-80)*48,(t+280)*48)
        ref,y=source[s],out[s]
        if kind=='tom':
            # Avoid the competing fundamental even if a tom shares the onset.
            competitors=[j for u,j in nearby if abs(t-u)<85]
            mask=np.minimum(*[pm.ownership(pm.powers(z,[80],pm.LOW)[0].sum(1),
                                           n,competitors,bank) for z in (ref,y)])
            if 36 in competitors:
                mask[:,:3]=0
            if 38 in competitors:
                mask[:,5:8]=0
            if mask.mean()<.035 and 36 not in competitors:
                continue
            trial=y
            best=loss(ref,y,'tom')[0]
            guards=[j for j,note in [('kick',36),('snare',38)] if note in competitors]
            for option in tom_candidates(ref,y,mask,competitors,end,n):
                cost,energy=loss(ref,option,'tom')
                if cost>=best or energy>loss(ref,y,'tom')[1]+.35:
                    continue
                if any(loss(ref,option,j)[0]>loss(ref,y,j)[0]+.02 for j in guards):
                    continue
                if pm.tom_guard(ref,y,option,0,[80]):
                    best,trial=cost,option
        else:
            trial=shell_edit(ref,y,kind,t,ref_env,base_env,end)
        err,level=loss(ref,y,kind)
        new,post=loss(ref,trial,kind)
        if new>err-.01 or post>level+.35 or abs(trial).max()>=.998:
            continue
        if kind=='tom' and any(loss(ref,trial,j)[0]>loss(ref,y,j)[0]+.02
                               for j in (['kick'] if 36 in competitors else [])+(['snare'] if 38 in competitors else [])):
            continue
        if kind=='tom' and not pm.tom_guard(ref,y,trial,0,[80]):
            continue
        if kind=='tom' and any(u!=t and abs(t-u)<218 for u in toms):
            lo=max(0,t-240)
            hi=t+420
            region=out[lo*48:hi*48]
            test=region.copy()
            test[(t-80-lo)*48:(t+280-lo)*48]=trial
            if pm.tom_guard(source[lo*48:hi*48],region,test,lo,[u for u in toms if abs(u-t)<218]):
                out[s]=trial
                events.append((t,kind,err,new))
            continue
        out[s]=trial
        events.append((t,kind,err,new))
    metal=sorted(set(t for t,n in active if n not in SHELL))
    hits=[]
    for t in metal:
        if not hits or t-hits[-1]>55:
            hits.append(t)
    runs=cymbal_context(source,hits)
    deltas={}
    for i in range(0,len(hits),80):
        part=hits[i:i+80]
        a,b=[tm.fingerprint(z,part,tm.METAL,pm.PHASES) for z in (source,base)]
        for t,db in zip(part,a-b):
            deltas[t]=db-.65*np.median(db,axis=(1,2),keepdims=True)
    for i,t in enumerate(hits):
        end=min(178,hits[i+1]-t-18) if i+1<len(hits) else 178
        if end<68 or any(abs(u-t)<240 for u in toms):
            continue
        s=slice((t-80)*48,(t+280)*48)
        ref,y=source[s],out[s]
        neighbours=runs.get(t,[t])
        context=np.median([deltas[u] for u in neighbours],axis=0)
        # Attenuate corrections under the snare transient.
        mask=np.ones((3,len(tm.METAL)-1))
        if any(abs(u-t)<38 and n==38 for u,n in shell):
            mask[0]*=.32
        trial=phase_edit(ref,y,'metal',end,mask,context)
        err,level=loss(ref,y,'metal')
        new,post=loss(ref,trial,'metal')
        if new+.02<err and post<=level+.15 and abs(trial).max()<.998:
            out[s]=trial
            events.append((t,'metal',err,new))
    return out,events,runs


def tom_candidates(ref,y,mask,competitors,end,note):
    """Distinguish a masked tom resonance from the competing kick body."""
    pivot={41:60,43:73,45:93,47:113,48:153,50:195}[note]
    for stop in sorted({min(end,105),min(end,155)}):
        yield balance_overlap(ref,y,mask,competitors,stop)
        yield phase_edit(ref,y,'tom',stop,np.sqrt(mask))
        ms=np.arange(len(y))/48-80
        fade=np.interp(ms,[-5,12,stop-25,stop],[0,1,1,0])
        for lo,hi in [(pivot*.82,pivot*1.35),(pivot*1.65,pivot*3.1)]:
            if 36 in competitors and lo<88:
                continue
            zone=slice(80*48,(80+stop)*48)
            z=band(y,lo,hi)
            amp=np.linalg.norm(band(ref,lo,hi)[zone])/(np.linalg.norm(z[zone])+1e-10)
            gain=np.clip(amp,.73,1.26)
            yield y+z*fade[:,None]*(gain-1)


def layer_pass(source,previous,rows,labels,samples,protected,ref_env,base_env):
    """Audition a quiet missing cymbal only between matching neighbours."""
    out=previous.copy()
    decisions=[]
    hits=sorted((t,n) for t,n,_ in rows if n not in SHELL)
    toms=[t for t,n,_ in rows if n in pm.TOMS]
    for t,n,v in rows:
        if n not in (36,38) or not allowed(t,len(source)//48,protected):
            continue
        if any(abs(u-t)<230 for u in toms) or any(abs(u-t)<80 for u,_ in hits):
            continue
        left=[r for r in hits if t-1000<r[0]<t]
        right=[r for r in hits if t<r[0]<t+1000]
        if not left or not right:
            continue
        u,j=left[-1]
        w,l=right[0]
        if (j not in samples or not labels.get(j) or labels.get(j)!=labels.get(l)
                or abs(t-u-(w-t))>max(16,.09*(t-u))):
            continue
        start,peak,rise=strike(ref_env,t,3)
        if start is None or abs(start)>16 or rise<4 or peak-strike(base_env,t,3)[1]<3:
            continue
        s=slice((t-80)*48,(t+280)*48)
        ref,y=source[s],out[s]
        # Require a deficit in the stereo side signal beyond the shell click.
        def level(x):
            z=band(x,6300,15000)[95*48:154*48]
            return np.std(z[:,0]-z[:,1])
        a,b=level(ref),level(y)
        if a<1.3*b or a<.0002:
            continue
        duration=min(275,w-t+40)
        layer=np.zeros_like(y)
        sample=samples[j][:duration*48]
        if len(sample)<duration*48:
            continue
        layer[80*48:(80+duration)*48]=band(sample,3300,18000)*np.interp(
            np.arange(duration*48)/48,[0,1,duration*.55,duration],[0,1,1,0])[:,None]
        factor=np.sqrt(max(0,a*a-b*b))/(level(layer)+1e-10)
        before,level0=loss(ref,y,'metal')
        best=before+.25*level0
        winner=None
        for strength in (.38,.65,.90):
            delta=layer*factor*strength
            if abs(delta).max()>.09 or abs(y+delta).max()>.995:
                continue
            error,level1=loss(ref,y+delta,'metal')
            if error+.25*level1<best-.04 and error<before and level1<level0:
                winner=y+delta
                best=error+.25*level1
        if winner is not None:
            out[s]=winner
            decisions.append((t,j,labels[j]))
    return out,decisions
