"""Source-only, event-conditioned additive templates at 10 ms resolution."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from .cymbal_context import SHELL
from .recovery import validate


def features(x):
    parts=[]
    for j in range(0,len(x)//480,512):
        a=x[j*480:min(j+512,len(x)//480)*480].reshape(-1,480,2)
        z=np.fft.rfft(a*np.hanning(480)[None,:,None],axis=1)
        ms=np.stack((z[:,:,0]+z[:,:,1],z[:,:,0]-z[:,:,1]),2)/2
        e=np.add.reduceat(abs(ms)**2,[0,1,2,3,5,9,16,24,32,46,65,88,116,146,170],axis=1)
        parts.append(np.sqrt(e[:,:-1]/43200))
    return np.concatenate(parts)


def learn(x,rows,length=65):
    """Fit overlapping band-amplitude envelopes by robust coordinate updates."""
    validate(x,rows)
    y=features(x)
    model=np.zeros_like(y)
    groups={}
    for t,n,v in rows:
        i=t//10
        if i>=6 and i+length<=len(y):
            groups.setdefault(n,[]).append((i,v/100))
    groups={n:g for n,g in groups.items() if len(g)>=3}
    profiles={}
    for _ in range(4):
        for n in sorted(groups,key=lambda n:-len(groups[n])):
            g=groups[n]
            idx=np.array([i for i,v in g])[:,None]+np.arange(length)
            gains=np.array([v for i,v in g])[:,None,None,None]
            prev=profiles.get(n,np.zeros_like(y[:length]))
            # Subtract all other strikes, including earlier tails of this note.
            local=y[idx]-model[idx]+prev*gains
            pre=idx[:,:6]-6
            floor=np.maximum(0,(y[pre]-model[pre]).mean(1,keepdims=True))
            est=np.median((local-.65*floor)/np.maximum(.35,gains),axis=0)
            new=.3*prev+.7*np.maximum(0,gaussian_filter1d(est,.65,axis=0))
            np.add.at(model,idx,(new-prev)*gains)
            profiles[n]=new
    return y,model,profiles,{n:len(g) for n,g in groups.items()}


def separate(y,model,profiles,rows):
    """Compare tail only, one strike and an extra voice. No MIDI editing."""
    events=[]
    metal=[n for n in profiles if n not in SHELL]
    for t,n,v in rows:
        i=t//10
        if n in SHELL or n not in profiles or i<16 or i+48>len(y):
            continue
        def band(z):
            return z[:,8:].reshape(-1)
        target=band(y[i-16:i+48])
        tail=band(model[i-16:i+48]).copy()
        def atom(j,shift):
            z=np.zeros_like(y[i-16:i+48])
            z[16+shift:]=profiles[j][:48-shift]
            return band(z)
        tail=np.maximum(0,tail-atom(n,0)*(v/100))
        residual=target-tail
        norm=max(1e-8,np.linalg.norm(target))
        null=np.linalg.norm(residual)/norm
        def trial(j,s):
            a=atom(j,s)
            weight=np.clip((a@residual)/max(1e-12,a@a),0,1.5)
            return np.linalg.norm(residual-a*weight)/norm,j,s,weight
        fixed=trial(n,0)
        best=min((trial(n,s) for s in range(-15,16)),key=lambda a:a[0]+abs(a[2])*.002)
        pos=best[2]
        primary=atom(n,pos)
        pair=best[0]
        other=None
        for j in metal:
            if j==n:
                continue
            for shift in (pos,0):
                alt=atom(j,shift)
                if (primary@alt)>.94*np.linalg.norm(primary)*np.linalg.norm(alt):
                    continue
                weights,err=nnls(np.column_stack((primary,alt)),residual)
                if min(weights)>.2 and max(weights)<1.6 and err/norm<pair-.04:
                    pair,other=err/norm,j
        events.append(dict(ms=t,note=n,advance_ms=-10*pos,tail=float(null),
                           current=float(fixed[0]),single=float(best[0]),pair=float(pair),
                           secondary=other,support=float(null-fixed[0])))
    return events
