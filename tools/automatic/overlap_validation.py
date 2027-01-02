"""Known-event SD3 overlap stress test. Accept a private kit, save no media."""
import numpy as np
from . import kit_decomposition as kd


def run(bank,seed=69142,*,independent=False):
    """Use irregular impulses, masked attacks, absences and shifted hypotheses."""
    rng=np.random.default_rng(seed)
    x=np.zeros((48000*42,2),dtype='f')
    rows=[]
    tests={}
    def add(t,n):
        v=int(rng.choice(list(bank[n])))
        z=bank[n][v][:48000]
        x[t*48:t*48+len(z)]+=z
        return v
    for i,t in enumerate(range(500,40000,650)):
        u=int(t+rng.integers(-55,56))
        n=(49,42)[i%2]
        delay=(0,0,0,0,60,-60,None)[i%7]
        if i%3:
            j=38 if i%4 else 36
            rows.append([u,j,add(u,j)])
        if i%5==1:
            rows.append([u-171,49,add(u-171,49)])
        v=add(u,n) if delay is not None else 94
        rows.append([u+(delay or 0),n,v])
        tests[u+(delay or 0),n]=delay
    x/=max(1e-8,abs(x).max())
    result={}
    for name,y in [('clean',x),('compressed',.6*np.tanh(3*x)+rng.normal(0,.0007,x.shape))]:
        if independent:
            from .attack_review import inspect
            e=inspect(y,rows)
        else:
            a,m,h,c=kd.learn(y,rows)
            e=kd.separate(a,m,h,rows)
        data=[(tests[r['ms'],r['note']],r) for r in e if (r['ms'],r['note']) in tests]
        shifted=[abs(r['advance_ms']-d)<=10 for d,r in data if d]
        correct=[abs(r['advance_ms'])<=10 for d,r in data if d==0]
        absent=[(r['contrast']<4 if independent else r['support']<.05) for d,r in data if d is None]
        result[name]={k:(sum(v),len(v)) for k,v in
                      [('shifted',shifted),('on_time',correct),('absent',absent)]}
    return result
