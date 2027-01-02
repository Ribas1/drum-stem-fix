"""Write a local interleaved original/output pair for the prepared Audio Unit."""
import struct
import numpy as np
from .recovery import validate


def write(path,source,rendered):
    for track in (source,rendered):
        validate(track,[])
    if (source.shape!=rendered.shape or len(source)>48000*600 or
        abs(source).max()>1 or abs(rendered).max()>=1):
        raise ValueError('Invalid native playback pair')
    with open(path,'xb') as f:
        f.write(struct.pack('<8sII',b'STEM79LE',48000,len(source)))
        for start in range(0,len(source),65536):
            s=slice(start,start+65536)
            f.write(np.column_stack((source[s],rendered[s])).astype('<f4').tobytes())
