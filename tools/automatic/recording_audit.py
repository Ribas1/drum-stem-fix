"""Find sustained discrepancies even if all versions miss the same passage."""
import numpy as np
from .iteration_review import levels,lane
from .recovery import validate


def inspect(source,audio,rows,probes=()):
    validate(source,rows)
    validate(audio,rows)
    if source.shape!=audio.shape:
        raise ValueError('Unaligned audio')
    x,y=levels(source),levels(audio)
    def context(t):
        return sorted(set(lane(n) for u,n,v in rows if abs(u-t)<=65))
    def entry(a,b,kind):
        s=slice(a,b)
        return dict(start=a*10,end=b*10,kind=kind,
                    error_db=float(np.mean(abs(x[s]-y[s]))),
                    source_db=float(np.mean(x[s])),render_db=float(np.mean(y[s])),
                    lanes=sorted(set(lane(n) for u,n,v in rows if a*10-65<=u<b*10+65)))
    regions=[]
    for tag,difference in [('under',x-y),('over',y-x)]:
        mask=(difference>8)&(np.maximum(x,y)>-65)
        # Group closely spaced departures of the same sign.
        idx=np.flatnonzero(mask)
        for group in np.split(idx,np.flatnonzero(np.diff(idx)>4)+1):
            if len(group)>=10:
                regions.append(entry(int(group[0]),int(group[-1])+1,tag))
    attacks=[]
    for t in probes:
        i=t//10
        if not 3<=i<len(x):
            raise ValueError('Probe outside source')
        attacks.append(dict(ms=t,context=context(t),source_rise=float(x[i]-x[i-3]),
                            output_rise=float(y[i]-y[i-3]),level=float(x[i])))
    return dict(regions=sorted(regions,key=lambda z:-z['error_db']),attacks=attacks)


def investigate(report,rows,draft):
    """Attach competing evidence to every flagged region. No edits."""
    for r in report['regions']+report['attacks']:
        a,b=(r['start'],r['end']) if 'start' in r else (r['ms'],r['ms'])
        def around(events):
            return [(t,n,v) for t,n,v in events if a-65<=t<=b+65]
        here=around(rows)
        old=around(draft)
        preceding=max((t for t,n,v in rows if t<a and lane(n)=='metal'),default=None)
        r['previous_metal_age_ms']=None if preceding is None else a-preceding
        r['draft']=old
        r['mapped']=here
        if any(lane(n)=='metal' for _,n,_ in here):
            tag='mapped cymbal'
        elif any(lane(n)=='metal' for _,n,_ in old):
            tag='draft only'
        elif here:
            tag='shell overlap'
        elif r.get('kind')=='over':
            tag='possible excess release'
        elif preceding is not None and a-preceding<3500 and 'start' in r:
            tag='check decay'
        else:
            tag='no nearby event'
        r['context_check']=tag
    return report
