"""M33. Source-relative phrase EQ, attack and tail verification."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .cymbal_transfer import _bands, _apply
from .cymbal_decay import profile, envelope, _db
from .cymbal_audit import _aligned
from .cymbal_continuity import regression


def describe(audio,times):
    p = np.stack([profile(audio[t*48:(t+180)*48]) for t in times])
    spectrum = p[:,3:15,:,:2].mean((1,3))
    bright = _db(spectrum[:,3:].sum(1))-_db(spectrum[:,:3].sum(1))
    e = envelope(p)
    attack = e[:,:5].mean(1)
    return np.stack([bright,attack,attack-e[:,10:18].mean(1)],axis=1)


def errors(ref,actual):
    delta = actual-ref
    return np.mean(abs(delta),0),np.mean(abs(np.diff(delta,axis=0)),0)


def fit(source,base,shell):
    """Estimate one smooth correction across the phrase, preserving kit phases."""
    metal = base-shell
    x,b,m = [_bands(y).mean(2) for y in (source,shell,metal)]
    def smooth(p,width):
        return gaussian_filter1d(p,width,axis=0)
    target = np.maximum(x-b,.12*x)
    weight = m/(m+b+1e-10)
    def curve(width):
        a,c = [smooth(gaussian_filter1d(y*weight,1,axis=1),width) for y in (target,m)]
        return np.clip(_db(a)-_db(c),-6,6)
    shared = curve(16)
    local = curve(1.6)
    gain = (.22*shared+.78*local)*smooth(weight,1)**.4
    adjusted = _apply(metal,np.repeat(gain[:,:,None],2,axis=2))
    # Correct residual envelope without suppressing a real change in accent.
    level = lambda y: _db(smooth(y.sum(1),.85))
    trim = np.clip(level(target)-level(_bands(adjusted).mean(2)),-3,3)
    trim *= smooth(m.sum(1)/(m.sum(1)+b.sum(1)+1e-10),1)
    amp = np.interp(np.arange(len(base)),np.arange(len(trim))*960+480,trim)
    return shell+adjusted*10**(amp[:,None]/20)


def spans(groups,length):
    intervals = []
    for g in groups:
        ticks = g['times']
        if len(ticks)<2 or min(ticks)<0 or (max(ticks)+180)*48>length:
            raise ValueError('Invalid phrase')
        intervals.append((min(ticks)-80,max(ticks)+360,ticks))
    merged = []
    for left,right,ticks in sorted(intervals):
        if merged and left<=merged[-1][1]:
            a,b,prev = merged.pop()
            left,right,ticks = a,max(b,right),prev+ticks
        merged.append((left,right,ticks))
    return [(max(0,l),min(length//48,r),sorted(set(t))) for l,r,t in merged]


def refine(source,base,shell,times):
    """Use residual errors in the full drums to steer the isolated cymbals."""
    target = describe(source,times)
    result = base
    grid = np.arange(len(base)//960)*20+10
    tilt = np.tanh((np.arange(13)-5.25)/1.15)
    for _ in range(2):
        delta = target-describe(result,times)
        curve = np.zeros((len(grid),13))
        for t,(bright,attack,decay) in zip(times,delta):
            u = grid-t
            # Keep the neighbouring stroke independent at fast tempos.
            band = np.interp(u,[-15,25,142,185],[0,1,1,0])
            amp = np.interp(u,[-15,5,45,110,158,185],[0,attack,attack,attack-decay,attack-decay,0])
            curve += (.82*amp+.56*bright*band)[:,None]+.75*bright*band[:,None]*tilt
        curve = gaussian_filter1d(np.clip(curve,-4,4),.52,axis=0)
        result = shell+_apply(result-shell,np.repeat(curve[:,:,None],2,axis=2))
    return result


def process(source,base,shell,rows,groups,cases=(),protected=()):
    _aligned(rows,source,base,shell)
    result = base.copy()
    report = []
    for left,right,ticks in spans(groups,len(base)):
        sl = slice(left*48,right*48)
        times = [t-left for t in ticks]
        x,a = source[sl],base[sl]
        ref,old = describe(x,times),describe(a,times)
        initial,trans = errors(ref,old)
        grid = np.arange(len(a))/48+left
        distance = np.minimum(grid-left,right-grid)
        for l,r in [(c['start'],c['end']) for c in cases]+[(u-350,u+350) for u in protected]:
            if l<right+80 and r>left-80:
                distance = np.minimum(distance,np.maximum(l-grid,grid-r))
        fade = np.sin(np.clip(distance/65,0,1)*np.pi/2)**2
        # Avoid processing an already close span.
        if max(trans.max(),initial.max())<.65:
            continue
        matched = fit(x,a,shell[sl])
        refined = refine(x,matched,shell[sl],times)
        change = (refined-a)*fade[:,None]
        best,amount = 0.,0.
        for scale in (1.,.65,.35):
            candidate = a+scale*change
            if abs(candidate).max()>=1:
                continue
            new = describe(candidate,times)
            after,steps = errors(ref,new)
            gain = .5*((initial-after).mean()+(trans-steps).mean())
            regress = (abs(new-ref)-abs(old-ref)).mean(1)
            if (gain>max(.055,best) and max(steps-trans)<.15 and max(after-initial)<.15
                    and max(regress)<.85):
                best,amount = gain,scale
                result[sl] = candidate
        final = describe(result[sl],times)
        after,steps = errors(ref,final)
        report.append(dict(start=left,end=right,times=ticks,scale=amount,
                           before=initial.tolist(),after=after.tolist(),
                           transitions=trans.tolist(),remaining=steps.tolist(),
                           flags=[int(t) for t,d in zip(ticks[1:],np.diff(old-ref,axis=0))
                                  if max(abs(d))>3]))
    return result,report,regression(source,base,result,cases)
