"""M44. Score one host-rendered additive layer against frozen stereo audio."""
import numpy as np


def levels(x, tom=False):
    """20 ms windows, 10 ms hop. Tom and metal use different frequency bands."""
    if x.ndim!=2 or x.shape[1]!=2 or len(x)<960 or not np.isfinite(x).all():
        raise ValueError('Need finite stereo audio')
    frames = np.lib.stride_tricks.sliding_window_view(x,960,axis=0)[::480]
    p = abs(np.fft.rfft(frames*np.hanning(960),axis=-1)/480)**2
    edges = [1,2,3,4,6,9,14,22] if tom else [64,90,120,160,200,245,290,340]
    return np.stack([10*np.log10(1e-10+p[:,:,i:j].mean((1,2)))
                     for i,j in zip(edges,edges[1:])],axis=1)


def evaluate(source, base, trial, tom=False):
    """Aligned windows start 60 ms before the event. Positive deltas improve."""
    if source.shape!=base.shape or base.shape!=trial.shape or len(base)<48000:
        raise ValueError('Need aligned windows of at least one second')
    x,a,b = [levels(y,tom) for y in (source,base,trial)]
    gain = (abs(a-x)-abs(b-x)).mean(1)
    # Choose the layer on alternating attack frames. The other frames
    # overlap, so the cross-check is diagnostic, not independent evidence.
    fit = float(gain[6:16:2].mean())
    check = float(gain[7:16:2].mean())
    tail = float(gain[16:].mean())
    worst = float(min(np.convolve(gain[16:],np.ones(10)/10,mode='valid')))
    rise = float(10*np.log10(np.mean(10**(x[6:10]/10))/np.mean(10**(x[:4]/10))))
    passed = (min(fit,check)>.25 and tail>=-.1 and worst>=-.75 and
              rise>1. and np.max(abs(trial))<1)
    return dict(fit=fit, check=check, tail=tail, worst=worst, rise=rise,
                passed=bool(passed))
