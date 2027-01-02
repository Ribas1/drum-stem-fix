"""Descriptive acoustic proxies for matched listening windows. No listener fitting."""
import numpy as np
from .guardrails import db
from .recovery import validate


def describe(x):
    validate(x,[])
    blocks=x[:len(x)//960*960].reshape(-1,960,2)
    bands=[]
    for i in range(0,len(blocks),128):
        f=np.fft.rfft(blocks[i:i+128]*np.hanning(960)[None,:,None],axis=1)
        p=abs(np.stack([f.mean(2),(f[:,:,0]-f[:,:,1])/2],axis=2))**2/172800
        bands.append(np.add.reduceat(p,[0,3,9,24,64,100,150,210,280,350],axis=1)[:,:-1])
    power=np.concatenate(bands)
    total=power.sum(2)
    low=total[:,:4].sum(1)
    high=total[:,4:].sum(1)
    all_=high+low
    relative=total/(1e-10+all_[:,None])
    shape=db(total)-db(all_)[:,None]
    return dict(colour=shape,brightness=db(high)-db(all_),bite=db(total[:,4])-db(all_),
                air=db(total[:,7:].sum(1))-db(all_),
                width=db(power[:,4:,1].sum(1))-db(high),
                flux=np.linalg.norm(np.diff(np.sqrt(relative),axis=0),axis=1),
                envelope=db(all_),decay=np.diff(db(high),axis=0),
                crest=db((blocks**2).max((1,2)))-db(all_),
                overlap=db(high)-db(total[:,1:4].sum(1)))


def compare(x,y):
    if x.shape!=y.shape:
        raise ValueError('Unaligned clips')
    a,b=describe(x),describe(y)
    return {k:float(np.mean(abs(a[k]-b[k]))) for k in a}


def preferences(results,choices):
    """Report pairwise agreement without turning preferences into targets."""
    report={}
    for song,preferred in choices.items():
        scores=results[song]
        for p in preferred:
            for other in scores:
                if other in preferred:
                    continue
                for field,value in scores[p].items():
                    wins,total=report.get(field,(0,0))
                    report[field]=(wins+int(value<scores[other][field]),total+1)
    return report
