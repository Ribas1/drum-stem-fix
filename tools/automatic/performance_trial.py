"""Experimental alternative. Never mutate the listening reference."""
import numpy as np
from . import groove,roll_recovery,roll_expression,timbre as tm
from .cymbal_context import SHELL
from .recovery import validate,TOMS


def attack(x):
    """First substantial 2 ms rise, measured relative to sample start."""
    frames=x[:len(x)//96*96].reshape(-1,96,2)
    rms=np.sqrt((frames**2).mean((1,2)))
    if not len(rms) or max(rms)<1e-6:
        return None
    return int(np.argmax(rms>=.35*max(rms))*2)


def calibrate(bank):
    result={}
    for n,layers in bank.items():
        bands=tm.KICK if n==36 else tm.SNARE if n==38 else tm.TOM if n in TOMS else tm.METAL
        result[n]={}
        for v,z in layers.items():
            delay=attack(z[:48*55])
            if delay is None or len(z)<48*160:
                continue
            fp=tm.fingerprint(z,[0],bands,tm.SHORT)[0]
            levels=10*np.log10((10**(fp/10)).sum((1,2)))
            result[n][v]=(delay,fp,levels)
    return result


def candidates(source,rows,bank,pads=()):
    """Trial only. Fit velocity layer and gain separately, require onset support."""
    validate(source,rows)
    kit=calibrate(bank)
    seq=sorted({t for t,n,v in rows if n in (36,38)})
    fits={t:groove.pulse(np.asarray(seq),i) for i,t in enumerate(seq)}
    result=[list(r) for r in rows]
    decisions=[]
    recovered,found=roll_recovery.recover(source,result,pads)
    groups=roll_expression.passages(source,recovered,found)
    for n in sorted(SHELL.intersection(kit)):
        layers=kit[n]
        hits=[(i,t,v) for i,(t,j,v) in enumerate(result) if j==n and t>=50 and
              (t+160)*48<=len(source) and all(abs(t-u)>150 for u in pads)
              and not any(m in SHELL and (u,m)!=(t,j) and abs(t-u)<50 for u,m,_ in rows)]
        if len(hits)<4 or len(layers)<2:
            continue
        bands=tm.KICK if n==36 else tm.SNARE if n==38 else tm.TOM
        ts=[t for i,t,v in hits]
        ref=np.concatenate([tm.fingerprint(source,ts[j:j+100],bands,tm.SHORT)
                            for j in range(0,len(ts),100)])
        energy=10*np.log10((10**(ref/10)).sum((2,3)))
        nearest=lambda v:min(layers,key=lambda w:abs(v-w))
        offset=np.median([level[0]-layers[nearest(v)][2][0]
                          for (_,_,v),level in zip(hits,energy)])
        for (i,t,v),target,level in zip(hits,ref,energy):
            def score(w):
                latency,fp,power=layers[w]
                gain=float(np.clip(level[0]-offset-power[0],-3,3))
                loss=tm.error(target[None],fp[None],False)[0]
                loss+=.3*np.abs(level-offset-power-gain).mean()+.025*abs(v-w)
                return float(loss),gain
            old=nearest(v)
            best=min(layers,key=lambda w:score(w)[0])
            margin=score(old)[0]-score(best)[0]
            chosen=best if margin>.55 and abs(v-best)<=18 else old
            velocity=chosen if chosen!=old else v
            shift=0
            fit=fits.get(t)
            observed=attack(source[(t-14)*48:(t+40)*48])
            if fit is not None and observed is not None and observed>=4 and n in (36,38):
                diff=observed-14-layers[chosen][0]
                if 3<=abs(diff)<=10 and abs(fit[0]-t-diff)<abs(fit[0]-t):
                    shift=diff
            if shift or velocity!=v:
                result[i]=[t+shift,n,velocity]
                decisions.append(dict(ms=t,note=n,shift=shift,velocity=velocity,
                                      gain_db=score(chosen)[1],margin=float(margin)))
    original=set(map(tuple,rows))
    result=sorted(result+[list(a) for a in recovered if tuple(a) not in original])
    validate(source,result)
    return result,decisions,groups,found
