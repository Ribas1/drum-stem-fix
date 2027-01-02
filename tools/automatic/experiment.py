"""Listening-only controls. Never feed these results to the reconstruction pipeline."""
import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter1d
from .recovery import validate


def isolate(reference,previous,latest,fixed,legacy_bed):
    """Transfer independent tone and dynamics characteristics at 48 kHz."""
    for x in [reference,previous,latest,fixed,legacy_bed]:
        validate(x,[])
        if x.shape!=latest.shape or len(x)%480:
            raise ValueError('Aligned 10 ms frames required')
    def colour(y):
        f,s,z=stft(y.T,48000,nperseg=2048,noverlap=1536)
        return f,z,gaussian_filter1d(np.mean(abs(z)**2,axis=(0,2)),8)
    def match(y,ref):
        f,z,p=colour(y)
        gain=10*np.log10((colour(ref)[2]+1e-10)/(p+1e-10))
        gain=np.clip(gain,-5,5)*np.clip((f-3400)/2200,0,1)
        return istft(z*10**(gain[None,:,None]/20),48000,nperseg=2048,noverlap=1536)[1].T[:len(y)]
    def env(y):
        return gaussian_filter1d(np.mean(y.reshape(-1,480,2)**2,axis=(1,2)),4)
    gain=10*np.log10((env(reference)+1e-9)/(env(latest)+1e-9))
    dynamics=np.interp(np.arange(len(latest))/480,np.arange(len(gain)),np.clip(gain,-3,3))
    return {'legacy bed':fixed+legacy_bed,'legacy colour':fixed+match(previous-fixed,legacy_bed),
            'legacy EQ':fixed+match(latest-fixed,legacy_bed),
            'legacy dynamics':latest*10**(dynamics[:,None]/20)}
