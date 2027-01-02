"""Independent checks for aligned stereo 48 kHz reconstructions."""
import numpy as np
from . import timbre as tm
from .cymbal_decay import profile
from .cymbal_context import SHELL
from .recovery import validate


def db(x):
    return 10*np.log10(1e-10+x)


def measurements(x):
    """10 ms levels, transients, stereo and low/mid body."""
    p=profile(x)
    level=db(p[:,:,:2].mean(2))
    side=db(p[:,:,2])-level
    env=db(p[:,:,:2].mean((1,2)))
    body=[]
    for i in range(0,len(p),512):
        f=x[i*480:min(len(p),i+512)*480].reshape(-1,480,2)
        s=abs(np.fft.rfft(f.mean(2)*np.hanning(480),axis=1))**2/43200
        body.append(db(np.add.reduceat(s,[0,2,6,16,30],axis=1)[:,:4]))
    return (level,side,env,np.diff(env,prepend=env[0]),np.concatenate(body))


def errors(ref,y):
    return np.array([np.mean(abs(a-b)) for a,b in zip(ref,measurements(y))])


def evaluate(source,y,rows):
    validate(source,rows)
    if source.shape!=y.shape:
        raise ValueError('Unaligned output')
    validate(y,rows)
    out=dict(zip(('bands','width','level','rise','body'),errors(measurements(source),y).tolist()))
    for name,bands,notes in [('kick',tm.KICK,{35,36}),('snare',tm.SNARE,{37,38,40}),
                             ('toms',tm.TOM,SHELL-{35,36,37,38,40}),
                             ('metal',tm.METAL,set(range(128))-SHELL)]:
        ts=sorted({t for t,n,v in rows if n in notes and (t+320)*48<=len(y)})
        if ts:
            err=[]
            for j in range(0,len(ts),100):
                f=lambda z:tm.fingerprint(z,ts[j:j+100],bands)
                err.extend(tm.error(f(source),f(y)))
            out[name]=float(np.mean(err))
    return out


def regressions(before,after,eps=1e-6):
    if set(before)!=set(after) or not np.isfinite([*before.values(),*after.values()]).all():
        raise ValueError('Missing or non-finite score')
    return [k for k in before if after[k]>before[k]+eps]


def verify(base,y,rows,final,regions):
    validate(base,rows)
    validate(y,final)
    if base.shape!=y.shape or rows!=final or abs(y).max()>=1:
        raise ValueError('Changed performance, invalid length or clipping')
    end=0
    for a,b in regions:
        if not end<=a<b<=len(y) or not np.array_equal(base[end:a],y[end:a]):
            raise ValueError('Changed outside approved region')
        end=b
    if not np.array_equal(base[end:],y[end:]):
        raise ValueError('Changed tail')
