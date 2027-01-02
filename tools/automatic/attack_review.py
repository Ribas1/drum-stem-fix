"""Independent attack review for uncertain timing. Never writes notes."""
import numpy as np
from .recovery import validate
from .cymbal_context import SHELL


def inspect(source,rows):
    validate(source,rows)
    shell=np.array([t for t,n,v in rows if n in SHELL])
    result=[]
    for t,n,v in rows:
        if n in SHELL or t<180 or (t+200)*48>len(source):
            continue
        x=source[(t-180)*48:(t+200)*48]
        blocks=np.lib.stride_tricks.sliding_window_view(x,480,axis=0)[::96]
        z=np.fft.rfft(blocks*np.hanning(480),axis=-1)[:,:,48:165]
        # Centered shell bleed is weaker in the stereo difference.
        power=.2*(abs(z)**2).mean(1)+.8*abs((z[:,0]-z[:,1])*.5)**2
        bands=np.add.reduceat(power,[0,20,47,80],axis=1)
        level=10*np.log10(1e-8+bands)
        time=np.arange(len(level))*2-175
        valid=np.flatnonzero(abs(time)<=125)
        prefix=np.vstack([np.zeros((1,4)),np.cumsum(level,axis=0)])
        def mean(a,b):
            return (prefix[valid+b]-prefix[valid+a])/(b-a)
        rise=.7*mean(0,6)+.3*mean(6,22)-mean(-18,-3)
        scores=np.median(rise,axis=1)-.014*abs(time[valid])
        idx=np.argmax(scores)
        score,i=scores[idx],valid[idx]
        # Backtrack to first broad rise. With a quiet floor the maximum
        # of the averaged window is often late.
        floor=level[i-18:i-3].mean(0)
        while i>2 and np.median(level[i-1]-floor)>max(3.,.25*score):
            i-=1
        onset=int(t+time[i])
        result.append(dict(ms=t,note=n,advance_ms=t-onset,contrast=float(score),
                           shell_overlap=bool(np.any(abs(shell-onset)<20))))
    return result
