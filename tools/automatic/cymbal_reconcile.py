"""Automatic post-pass for a calibrated kit and an aligned, pre-refinement draft."""
import numpy as np
from .cymbal_context import SHELL
from .metal_track import envelope, signatures, voice
from .recovery import validate


def _independent(mid, t, u):
    # A late stereo bloom alone cannot establish a second strike.
    if u-t < 12:
        return False
    valley = min(mid[t+4:u])
    return min(max(mid[t-4:t+8]),max(mid[u-5:u+12]))-valley > 5


def _runs(times):
    for i,t in enumerate(times):
        for u in times[i+1:]:
            step = u-t
            if step>1500:
                break
            if step<220:
                continue
            group=[t,u]
            for z in times[i+1:]:
                if z <= group[-1]:
                    continue
                gap=z-group[-1]
                if gap>1.08*step:
                    break
                if abs(gap-step)<=.08*step:
                    group.append(z)
            if len(group)>=4:
                yield group


def _sustained(kit,labels):
    # A bright splash or choked articulation can win the short attack
    # comparison yet be silent during the second half of a sustained hit.
    from .iteration_review import levels
    bank={}
    for n,vels in kit.items():
        if labels.get(n)!='crash' or not vels:
            continue
        take=vels[max(vels)]
        if len(take)<33600:
            continue
        env=levels(take[:33600])
        if np.median(env[45:65])>=max(-65,np.median(env[4:16])-13):
            bank[n]=take
    return signatures(bank)


def plan(source,rows,draft,kit,labels,pads=(),*,analysis=None):
    validate(source,rows)
    validate(source,draft)
    mid,side=envelope(source) if analysis is None else analysis
    if len(mid)!=len(source)//48 or len(side)!=len(mid):
        raise ValueError('Unaligned envelope')
    metal=sorted(tuple(r) for r in rows if r[1] not in SHELL)
    shells=sorted(tuple(r) for r in rows if r[1] in SHELL)
    output=set(metal)
    changes=[]
    def safe(t):
        return 160<=t<len(mid)-500 and all(not -200<=t-p<=1300 for p in pads)
    def hat(n):
        return labels.get(n,'').endswith('hat')
    def room(t):
        return safe(t) and all(abs(u-t)>85 for u,n,v in output)
    # A lost draft onset coinciding with snare masking needs a renewed,
    # sustained side signal and a separate direct rise after the snare.
    for t,n,v in sorted(draft):
        if not hat(n) or n not in kit or not room(t):
            continue
        snares=[u for u,j,_ in shells if j in (38,40) and 55<=t-u<=110]
        if not snares:
            continue
        s=max(snares)
        floor=np.median(side[t-48:t-10])
        tail=np.median(side[t+30:t+85])
        if tail<max(-55,floor+10) or max(side[t-10:t+25])<floor+6:
            continue
        trough=min(mid[s+10:s+28])
        direct=next((a for a in range(s+20,t+1) if np.mean(mid[a:a+12])>trough+4),None)
        if direct is None or not room(direct):
            continue
        new=(direct,n,v)
        output.add(new)
        changes.append(dict(kind='masked',old=[],new=new,draft=t))
    # A short gap in a regular pattern also needs an independent attack
    # in the original. Never fill a grid using timing alone.
    for a,b,c,d in zip(metal,metal[1:],metal[2:],metal[3:]):
        if len({r[1] for r in (a,b,c,d)})!=1 or not hat(c[1]) or c[1] not in kit:
            continue
        step=(c[0]-a[0])/2
        if not 125<=step<=500 or abs(b[0]-a[0]-step)>10:
            continue
        count=round((d[0]-c[0])/step)
        if count not in (2,3) or abs(d[0]-c[0]-count*step)>18:
            continue
        for j in range(1,count):
            t=round(c[0]+j*step)
            if not room(t) or any(abs(u-t)<55 for u,_,_ in shells):
                continue
            pre=np.median(mid[t-55:t-12])
            post=np.median(mid[t+15:t+70])
            if post<max(-48,pre+2) or np.median(side[t+5:t+80])<-55:
                continue
            onset=next((u for u in range(t-18,t+19) if np.mean(mid[u:u+10])>pre+2),None)
            if onset is None or not room(onset):
                continue
            new=(onset,c[1],max(1,int(round(np.median([r[2] for r in (a,b,c,d)])*10**(min(0,post-max(mid[onset:onset+50]))/40)))))
            output.add(new)
            changes.append(dict(kind='gap',old=[],new=new))
    # Compare late energy after the drum transient. Require a recurring
    # voice, source sustain, partial stacking and consistent tails.
    candidates={}
    for t,n,v in metal:
        if not hat(n) or not safe(t):
            continue
        if np.median(mid[t+100:t+175])<max(-44,max(mid[t:t+40])-8):
            continue
        if np.median(side[t+95:t+175]) < -49:
            continue
        stacked=[r for r in metal if abs(r[0]-t)<=45 and r!=(t,n,v)]
        if len(stacked)>1 or (stacked and labels.get(stacked[0][1])!='crash'):
            continue
        candidates.setdefault(n,{})[t]=[(t,n,v),*stacked]
    used=set()
    for n,events in candidates.items():
        for group in sorted(_runs(sorted(events)),key=len,reverse=True):
            if used.intersection(group):
                continue
            layers=[t for t in group if len(events[t])==2]
            if len(layers)<2 or len(layers)==len(group):
                continue
            # Abstain if this would split an existing layered phrase
            # simply because its hat articulation changes at the boundary.
            step=float(np.median(np.diff(group)))
            def stacked_at(pos):
                return (any(hat(j) and abs(u-pos)<.08*step for u,j,_ in metal)
                        and any(labels.get(j)=='crash' and abs(u-pos)<.08*step for u,j,_ in metal))
            # A double already in the draft forms its own boundary.
            # An ambiguous neighbouring stack may belong to this run.
            if any(stacked_at(pos) and sum(j not in SHELL and abs(u-pos)<=45
                                         for u,j,_ in draft)<2
                   for pos in (group[0]-step,group[-1]+step)):
                continue
            if any(_independent(mid,*sorted((t,events[t][1][0]))) for t in layers):
                continue
            if any(np.ptp([np.median(x[t+105:t+175]) for t in group])>5 for x in (mid,side)):
                continue
            # Preserve a second voice reported independently by the draft.
            if any(sum(j not in SHELL and abs(u-t)<=45 for u,j,v in draft)>1 for t in group):
                continue
            bank=_sustained(kit,labels)
            if not bank:
                continue
            _,note=voice(source,group,bank,labels,'crash')
            used.update(group)
            for t in group:
                old=events[t]
                new=(t,note,old[0][2])
                output.difference_update(old)
                output.add(new)
                changes.append(dict(kind='phrase',old=old,new=new))
    result=sorted(output.union(shells))
    validate(source,result)
    return result,changes


def _tails(source,base,rows,kit,labels,pads):
    from .iteration_review import levels
    a,b=levels(source),levels(base)
    bank=_sustained(kit,labels)
    edits=[]
    for t,n,v in rows:
        i=t//10
        if not bank or labels.get(n)!='closed hat' or i<12 or i+92>=len(a):
            continue
        if any(-200<=t-p<=1300 for p in pads):
            continue
        if any(14<u-t<750 or (j not in SHELL and j!=n and abs(t-u)<=14) for u,j,_ in rows):
            continue
        s=slice(i+26,i+66)
        if (np.median(a[s]-b[s])<12 or np.percentile(a[s],20)<-54
                or np.median(a[s])<np.median(a[i-10:i-2])+3):
            continue
        _,note=voice(source,[t],bank,labels,'crash')
        edits.append(dict(kind='tail',old=[(t,n,v)],new=(t,note,v)))
    return edits


def _shape(x,y):
    # Derive smooth gains only. Never transfer source samples or phase.
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import istft
    from .phrase_voice import _frames
    from .timbre import MS
    bins=np.array([0,2,4,8,15,27,46,70,100,132,175,215,265,330,410,513])
    def power(f):
        p=np.add.reduceat(abs(f)**2,bins[:-1],axis=1)
        return gaussian_filter1d(p,1.3,axis=-1)
    z=_frames(y)
    target=power(_frames(x))
    p=power(z)
    ratio=10*np.log10((target+1e-10)/(p+1e-10))
    limit=np.interp(bins[:-1],[0,20,100,410],[2,3,7,3])[None,:,None]
    gain=np.clip(.83*ratio,-1.45*limit,limit)
    centers=(bins[:-1]+bins[1:]-1)/2
    freq=np.arange(513)
    i=np.searchsorted(centers,freq).clip(1,len(centers)-1)
    alpha=np.clip((freq-centers[i-1])/(centers[i]-centers[i-1]),0,1).astype('f')[:,None]
    g=(gain[:,i-1]*(1-alpha)+gain[:,i]*alpha).astype('f')
    wav=istft(z*10**(g/20),48000,nperseg=1024,noverlap=768)[1].T
    result=(wav@MS.astype('f')*2)[:len(y)]
    # Follow the source attack envelope without modulating low drums.
    from scipy.signal import butter,sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    hp=butter(3,3500,fs=48000,btype='highpass',output='sos')
    def high(track):
        return sosfiltfilt(hp,track,axis=0)@MS
    def level(z):
        return uniform_filter1d(z*z,480,axis=0)
    top=high(result)
    change=10*np.log10((1e-10+np.maximum(0,level(high(x))))/(1e-10+np.maximum(0,level(top))))
    db=gaussian_filter1d(np.clip(change[::48],-6,5),2,axis=0)
    curve=np.column_stack([np.interp(np.arange(len(top))/48,np.arange(len(g)),g) for g in db.T])
    return result+((top*(10**(.72*curve/20)-1))@MS*2)


def render(source,base,rows,draft,kit,labels,pads=()):
    """Return stereo audio, events and evidence. Kit[note][velocity] starts at attack."""
    from scipy.signal import butter,sosfiltfilt
    validate(base,rows)
    if base.shape!=source.shape or abs(base).max()>=1:
        raise ValueError('Unaligned or clipped base')
    result,changes=plan(source,rows,draft,kit,labels,pads)
    tails=_tails(source,base,result,kit,labels,pads)
    for h in tails:
        result.remove(h['old'][0])
        result.append(h['new'])
    result.sort()
    validate(source,result)
    changes.extend(tails)
    y=base.copy()
    hp=butter(3,3600,fs=48000,btype='highpass',output='sos')
    for h in sorted(changes,key=lambda h:h['new']):
        t,n,v=h['new']
        bank=kit[n]
        length=dict(tail=1700,phrase=590,masked=230,gap=190)[h['kind']]
        start=t*48
        sample=bank[min(bank,key=lambda a:abs(a-v))][:min(length*48,len(y)-start)]
        if len(sample)<8400 or sample.ndim!=2 or sample.shape[1]!=2 or not np.isfinite(sample).all():
            raise ValueError('Invalid kit sample')
        region=slice(start,start+len(sample))
        prior=sosfiltfilt(hp,y[region],axis=0)
        ref=sosfiltfilt(hp,source[region],axis=0)
        layer=sosfiltfilt(hp,sample,axis=0)
        def rms(z):
            return np.sqrt(np.mean(z**2)+1e-13)
        scale=min(3,rms(ref[960:7200])/rms(layer[960:7200]))
        if rms(layer)<1e-6:
            raise ValueError('Silent sample')
        ms=np.arange(len(layer))/48
        weight=np.minimum(np.clip(ms/3,0,1),np.clip((ms[-1]-ms)/min(80,ms[-1]/3),0,1))
        if h['old']:
            # Leave concurrent shell attacks and later interleaved hits intact.
            for u,j,_ in result:
                if -45<u-t<length and (j in SHELL or u!=t):
                    weight*=np.interp(ms-(u-t),[-12,0,28,65],[1,.12,.12,1])
            if h['kind']=='phrase':
                weight*=np.interp(ms,[0,160,360,600],[.85,.85,.25,0])
            y[region]+=(weight[:,None]*.86)*(layer*scale-prior)
        else:
            y[region]+=weight[:,None]*.54*scale*layer
    # Block interiors use symmetric context for smooth STFT boundaries.
    out=np.empty_like(y)
    for a in range(0,len(y),48000*8):
        b=min(len(y),a+48000*8)
        l=max(0,a-8192)
        r=min(len(y),b+8192)
        out[a:b]=_shape(source[l:r],y[l:r])[a-l:b-l]
    for p in pads:
        a=max(0,(p-200)*48);b=min(len(y),(p+1400)*48)
        weight=np.interp(np.arange(a,b)/48-p,[-200,-150,1300,1400],[0,1,1,0])[:,None]
        out[a:b]+=weight*(base[a:b]-out[a:b])
    # Silence in both source channels for an extended interval is
    # definitive. Ramp the kit noise floor down only within that interval.
    silent=np.all(source==0,axis=1)
    edges=np.flatnonzero(np.diff(np.r_[False,silent,False]))
    for l,r in edges.reshape(-1,2):
        if r-l>=4800:
            out[l:r]*=np.interp(np.arange(r-l),[0,960,r-l-960,r-l-1],[1,0,0,1])[:,None]
    if not np.isfinite(out).all() or abs(out).max()>=1:
        raise ValueError('Invalid output or clipping')
    return out,result,changes
