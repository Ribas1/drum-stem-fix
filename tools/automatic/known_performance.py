"""Reproducible diagnostic impulses, no reference song or performance data."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def cases(seed,seconds=64):
    rng=np.random.default_rng(seed)
    rows=[]
    t=800.
    while t<seconds*1000-2600:
        step=60000/rng.choice([79,105,126,150,184])/2
        beats=int(rng.choice([6,7,8,10]))
        voice=int(rng.choice([42,46,49,51,52,55,24,97]))
        for i in range(beats):
            ms=round(t)+int(rng.integers(-7,8))
            def hit(at,n):
                rows.append([at,n,int(rng.integers(52,119))])
            if rng.random()<.86:
                hit(ms,voice)
            if i%2==0:
                hit(ms,38 if i%4==2 else 36)
            if rng.random()<.25:
                hit(ms+round(step/2),36)
            if i==beats-1:
                if rng.random()<.55:
                    for j,n in enumerate([47,45,43]):
                        hit(ms+round(j*step/3),n)
                else:
                    hit(ms+int(rng.choice([0,72,112])),49 if voice!=49 else 51)
            t+=step
        if t>=seconds*1000-3000:
            break
    return sorted(r for r in rows if r[0]<seconds*1000-700)


def group(n,labels):
    return {36:'kick',38:'snare',41:'tom',43:'tom',45:'tom',47:'tom',
            48:'tom',50:'tom'}.get(n,labels.get(n,'unknown'))


def score(truth,draft,labels,tolerance=25):
    """Match once per family, maximizing cardinality before minimizing lag."""
    result={}
    for name in sorted({group(n,labels) for t,n,v in truth+draft}):
        a,b=[np.array([r for r in v if group(r[1],labels)==name]).reshape(-1,3)
             for v in (truth,draft)]
        lag=np.abs(a[:,None,0]-b[None,:,0])
        i,j=linear_sum_assignment(np.where(lag<=tolerance,lag,1e9))
        ok=lag[i,j]<=tolerance
        i,j=i[ok],j[ok]
        result[name]=[len(a),len(b),len(i),int(lag[i,j].sum()),
                      int(abs(a[i,2]-b[j,2]).sum()),int((a[i,1]==b[j,1]).sum())]
    return result


def summarize(reports):
    a,b,h,t,v,n=map(int,np.sum([s for rep in reports for s in rep.values()],axis=0))
    return dict(truth=a,predicted=b,matched=h,precision=h/max(1,b),recall=h/max(1,a),
                f1=2*h/max(1,a+b),timing_ms=t/h if h else None,
                velocity_mae=v/h if h else None,exact=n/max(h,1))
