"""Release gates for the offline renderer. Listening fixtures are evaluation only."""
import numpy as np
from . import guardrails as qa
from .recovery import validate


def compare(source,before,after,rows,clips=()):
    for z in (source,before,after):
        validate(z,rows)
        if z.shape!=source.shape:
            raise ValueError('Shape mismatch')
    if abs(after).max()>=1:
        raise ValueError('Clipping')
    checks=[]
    for name,a,b in [('full',0,len(source)//48),*clips]:
        if not 0<=a<b<=len(source)//48:
            raise ValueError('Invalid check interval')
        r=[[t-a,n,v] for t,n,v in rows if a<=t<b]
        s=slice(a*48,b*48 if name!='full' else None)
        prev,next_=[qa.evaluate(source[s],x[s],r) for x in (before,after)]
        checks.append(dict(name=name,before=prev,after=next_,worse=qa.regressions(prev,next_)))
    return checks


def review_shells(source,base,control,alternative,rows,changes,scale):
    """Test actual paired bounces. Never use a rejected mix as the next input."""
    for x in (source,base,control,alternative):
        validate(x,rows)
        if source.shape!=x.shape:
            raise ValueError('Unaligned bounces')
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid gain')
    # Only import differences near the proposed events. Avoid moving
    # unrelated round-robin changes elsewhere into the comparison.
    weight=np.zeros(len(base),dtype='f')
    gain=np.zeros_like(weight)
    for h in changes:
        t=h['ms']
        a=max(0,t-25)
        b=min(t+235,len(base)//48)
        sl=slice(a*48,b*48)
        ramp=np.interp(np.arange(a*48,b*48)/48-t,[-25,-10,105,235],[0,1,1,0])
        gain[sl]=np.where(ramp>weight[sl],h.get('gain_db',0),gain[sl])
        weight[sl]=np.maximum(ramp,weight[sl])
    return base+weight[:,None]*scale*(alternative*10**(gain[:,None]/20)-control)
