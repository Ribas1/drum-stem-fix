"""Offline local pulse and accent recovery. Times are integer milliseconds."""
import numpy as np
from .performance_match import envelopes
from .recovery import validate


def pulse(times, i):
    """Estimate this strike's position from its neighbours, excluding itself."""
    t=times[i]
    lo=max(0,i-9)
    hi=min(len(times),i+10)
    around=times[lo:hi]
    gaps=np.diff(around)
    near=np.flatnonzero((gaps<85)|(gaps>650))
    a=max([j+1 for j in near if j<i-lo],default=0)
    b=min([j+1 for j in near if j>=i-lo],default=len(around))
    here=i-lo-a
    z=around[a:b]
    if here<2 or len(z)-here<3 or len(z)<9:
        return
    gaps=np.diff(z)
    gaps=np.delete(gaps,[here-1,here])
    # Infer a subdivision from repeated adjacent intervals. Rest positions
    # are used to estimate phase but never populated with new notes.
    tol=np.clip(gaps*.075,7,22)
    support=(abs(gaps[:,None]-gaps)<=tol[:,None]).sum(1)
    if max(support)<max(4,len(gaps)*.48):
        return
    step=np.median(gaps[support>=max(support)-1])
    if not 100<=step<=310:
        return
    slots=np.rint(np.diff(z)/step)
    if min(slots)<1 or max(slots)>3:
        return
    ticks=np.r_[0,np.cumsum(slots)]
    ticks-=ticks[here]
    others=ticks!=0
    phase=np.median((z-ticks*step)[others])
    for width in (.23,.16,.12):
        use=others & (abs(z-(phase+ticks*step))<=max(8,width*step))
        if use.sum()<max(6,.70*others.sum()) or min(ticks[use])>=0 or max(ticks[use])<=0:
            return
        step,phase=np.polyfit(ticks[use],z[use],1)
    scatter=np.median(abs(z[use]-phase-ticks[use]*step))
    if scatter>max(5,.055*step) or abs(phase-t)>.22*step:
        return
    return float(phase),float(step),float(scatter),z[use]


def recover(source,events,preserved=(),*,dynamics=True):
    rows=list(events)
    validate(source,rows)
    shell=[(int(t),int(n),int(v)) for t,n,v in rows if n in (36,38)]
    times=np.array(sorted({t for t,_,_ in shell}),dtype=int)
    if len(times)<9:
        return rows,[]
    env=envelopes(source)
    levels={}
    voices={}
    for t,n,v in shell:
        voices.setdefault(t,[]).append((n,v))
        if t<50 or t+100>=env.shape[1]*2:
            continue
        i=t//2
        z=env[0] if n==36 else .4*env[1]+.6*env[2]
        body=z[i:i+38]
        levels[t,n]=(float(np.percentile(body,80)),float(body.max()-np.median(z[i-19:i-6])))
    edits={}
    log=[]
    for i,t in enumerate(times.tolist()):
        if len(voices[t])!=1 or any(abs(u-t)<100 for u in preserved):
            continue
        n,v=voices[t][0]
        if (t,n) not in levels or v<68:
            continue
        fit=pulse(times,i)
        if fit is None:
            continue
        phase,step,scatter,peers=fit
        refs=[(levels[u,n][0],w) for u in peers if len(voices[u])==1
              for m,w in voices[u] if n==m and w>=68 and (u,n) in levels]
        level,rise=levels[t,n]
        # Sparse backbeats need a wider context than the pulse estimator.
        if n==38:
            refs=[(levels[u,m][0],w) for u,m,w in shell
                  if m==n and w>=68 and 0<abs(u-t)<=24*step and
                  len(voices[u])==1 and (u,m) in levels]
        # An earlier kick tail may mask the bass rise. Require independent
        # low-mid and beater transients in that case.
        j=t//2
        attack=env[1:3,j:j+18].max(1)-np.median(env[1:3,j-19:j-6],axis=1)
        if n==36 and min(attack)>5:
            rise=max(rise,5)
        if rise<3 or len(refs)<2:
            continue
        base,center=np.median(refs,axis=0)
        if level<base-12:
            continue
        delta=phase-t
        shift=0
        # Small offsets are part of the performance. Keep the strongest
        # transients closer to their recorded onsets.
        if abs(delta)>max(6,1.35*scatter):
            shift=int(np.clip(round(delta*(.58 if rise>15 else .75)),-22,22))
        desired=center+np.clip((level-base)*1.6,-17,12)
        dv=int(np.clip(round((desired-v)*.68),-12,12))
        if v<80 and dv>0:
            dv=min(4,dv)
        if abs(dv)<3 or not dynamics:
            dv=0
        new=int(np.clip(v+dv,1,127))
        if (t+shift+95)*48>len(source):
            continue
        if shift or new!=v:
            edits[t,n]=(t+shift,n,new)
            log.append(dict(ms=t,note=n,velocity=v,after=list(edits[t,n]),
                            pulse_ms=round(step,2),target_ms=round(phase,2),
                            scatter_ms=round(scatter,2),relative_db=round(level-base,2)))
    out=[(tuple if isinstance(row,tuple) else list)(edits[row[0],row[1]])
         if (row[0],row[1]) in edits else row for row in rows]
    validate(source,out)
    return (sorted(out,key=tuple) if edits else rows),log


def render(source, control, trial, rows, edits):
    """Match relative shell levels and isolate edits from kit round-robin changes.

    Supply aligned kick/snare buses with identical gain, before master FX.
    rows is the final event list. The original waveform is never mixed in.
    """
    from scipy.signal import butter, sosfiltfilt
    validate(source, rows)
    if any(x.shape!=source.shape or x.dtype.kind!='f' or not np.isfinite(x).all()
           for x in (control,trial)):
        raise ValueError('Expected aligned floating point stereo shell buses')
    result=control.copy()
    if not edits:
        return result,[]
    filters={n:butter(3,band,fs=48000,btype='bandpass',output='sos')
             for n,band in [(36,(40,135)),(38,(550,3300))]}

    def level(x,t,n):
        z=x[(t-30)*48:(t+95)*48]
        y=sosfiltfilt(filters[n],z,axis=0)[1440:(95 if n==36 else 74)*48]
        return float(10*np.log10(1e-12+np.mean(y*y)))

    old={(h['after'][0],h['note']):h['ms'] for h in edits}
    levels={}
    for t,n,_ in rows:
        u=old.get((t,n),t)
        if n in filters and min(u,t)>=30 and (max(u,t)+95)*48<=len(source):
            levels[t,n]=[level(source,u,n),level(control,u,n),level(trial,t,n)]
    centers={n:np.median([v for (_,j),v in levels.items() if j==n],axis=0)
             for n in {key[1] for key in old if key in levels}}
    report=[]
    for (t,n),u in sorted(old.items()):
        if (t,n) not in levels:
            raise ValueError('Edit missing or too close to boundary')
        ref,before,after=levels[t,n]-centers[n]
        db=float(np.clip(.8*(ref-after),-4,4))
        a=min(t,u)-12
        b=min(len(source)//48,max(t,u)+175)
        later=[j for j,m in levels if j>t]
        if later:
            b=min(b,min(later)-14)
        if b<=t+40:
            raise ValueError('Overlapping shell edits')
        sl=slice(a*48,b*48)
        axis=np.arange((b-a)*48)/48
        blend=np.interp(axis,[0,10,b-a-min(48,(b-t)*.35),b-a],[0,1,1,0])[:,None]
        result[sl]+=blend*(trial[sl]*10**(db/20)-result[sl])
        report.append(dict(ms=int(t),note=int(n),gain_db=db,
                           before_db=float(abs(ref-before)),
                           after_db=float(abs(ref-(level(result,t,n)-centers[n][1])))))
    return result,report
