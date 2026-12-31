"""Reproducible M36 diagnostic. Only synthetic impulses, no audio files."""
import numpy as np
from scipy.signal import butter, sosfilt

from .overlap_check import compare

_SHELLS = {36: 65, 38: 195, 41: 86, 43: 102, 45: 121, 47: 145, 48: 171, 50: 228}
# Label, lower and upper filter edges (Hz), amplitude decay rate per second.
_METAL = {42: ('closed hat', 7600, 14700, 36), 46: ('open hat', 6900, 15500, 11),
          49: ('crash', 3850, 12800, 5), 51: ('ride', 4500, 8400, 7),
          53: ('bell', 3500, 5100, 10), 52: ('China', 5300, 9800, 5),
          55: ('splash', 6000, 13800, 12)}


def _sample(rng, note, velocity):
    if note in _SHELLS:
        t = np.arange(7680) / 48000
        freq = _SHELLS[note] * (1 + (velocity - 90) * .0004)
        tone = np.sin(2*np.pi*freq*t + 1.6*(1 - np.exp(-65*t)))
        noise = rng.normal(size=len(t)) * np.exp(-t * (28 if note == 38 else 95))
        mono = tone * np.exp(-t * (16 if note == 36 else 12))
        mono += noise * (1.6 if note == 38 else .25)
        x = np.column_stack([mono, mono * .91])
    else:
        _, lo, hi, decay = _METAL[note]
        t = np.arange(48000) / 48000
        filt = butter(3, [lo, hi], fs=48000, btype='band', output='sos')
        x = sosfilt(filt, rng.normal(size=(len(t), 2)), axis=0)
        x *= np.exp(-decay * t[:, None] * (1 + .002 * (velocity - 90)))
        x[:, 0] *= 1 + (note % 3 - 1) * .18
    return x / np.sqrt(np.mean(x[:7680]**2))


def _backgrounds(rng):
    for tail in (49, 52, 51, 46):
        for mask in ('wash', 'kick', 'snare', 'both', 'tom', 'cymbal'):
            x = _sample(rng, tail, 86)[9600:24960] * .5
            if mask in ('kick', 'both'):
                x[7680:] += _sample(rng, 36, 85)
            if mask in ('snare', 'both'):
                x[7680:] += _sample(rng, 38, 94)
            if mask == 'tom':
                x[7680:] += _sample(rng, 45, 99)
            if mask == 'cymbal':
                x[7680:] += _sample(rng, 49, 83)[:7680]
            yield mask, x


def run(seed=815):
    rng = np.random.default_rng(seed)
    labels = {n: params[0] for n, params in _METAL.items()}
    bank = {(n, v): (None, None, _sample(rng, n, v))
            for n in (*_SHELLS, *_METAL) for v in (60, 90, 110)}
    return compare(bank, labels, 90, _backgrounds(rng), include_wash=True)


if __name__ == '__main__':
    for key, counts in sorted(run().items()):
        print(key, dict(counts))
