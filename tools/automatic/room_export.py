"""Private 5.6 s listening comparisons. Output stays in the caller's directory."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .pipeline import save
from .recovery import validate


def export(dest,clips):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for i,(label,review,takes,back,gain) in enumerate(clips):
        fields=['Original','M51','M62','M79']
        if review:fields+=['M57','M66']
        if list(takes)[:len(fields)]!=fields:
            raise ValueError('Missing or unordered takes')
        if not 0<gain or not np.isfinite(gain):
            raise ValueError('Invalid mix gain')
        for z in [back,*takes.values()]:
            validate(z,[])
            if z.shape!=(268800,2):
                raise ValueError('Need 5.6 second stereo takes')
        key=str(i)
        def rms(x):return float(np.sqrt(np.mean(x.astype(float)**2)))
        if min(map(rms,takes.values()))<1e-8:
            raise ValueError('Silent take')
        normal=[z*(rms(takes['M51'])/rms(z)) for z in takes.values()]
        for mix in (0,1):
            tracks=[back+gain*z if mix else z.copy() for z in normal]
            peak=max(abs(z).max() for z in tracks)
            if not np.isfinite(peak) or peak<1e-8:raise ValueError('Invalid playback level')
            trim=.93/peak
            for j,z in enumerate(tracks):
                z[:480]*=np.linspace(0,1,480)[:,None]
                z[-480:]*=np.linspace(1,0,480)[:,None]
                wavfile.write(dest/f'{key}-{mix}-{j}.wav',48000,np.rint(z*trim*32768).astype('<i2'))
        manifest.append(dict(id=key,label=label,review=review,names=list(takes),
                             changed=not np.array_equal(takes['M62'],takes['M79'])))
    if not manifest:raise ValueError('Empty review')
    save(dest/'clips.json',manifest)
    (dest/'index.html').write_bytes(Path(__file__).with_name('listening_room.html').read_bytes())
