"""Check an offline edit against its approved event plan and audio windows."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import mido
from refinement.plan import apply


def events(path):
    score = mido.MidiFile(path)
    if score.type == 2:
        raise ValueError('Asynchronous MIDI')
    elapsed = 0.
    notes = []
    for msg in score:
        elapsed += msg.time
        if msg.type == 'note_on' and msg.velocity and msg.channel == 9:
            notes.append((round(elapsed*1000), msg.note, msg.velocity))
    return sorted(notes)


def verify_midi(before, after, edits, hat_map):
    expected = apply(events(before), edits, hat_map)
    actual = events(after)
    if expected != actual:
        raise ValueError('Channel 10 onsets differ from edit plan')
    return len(actual)


def verify_audio(before, after, windows, mix_gain, tolerance=2):
    """Check pairs (drums, mix) of stereo PCM16 WAVs in bounded blocks.

    Windows are half-open millisecond intervals. They may overlap. The mix
    must keep the accompaniment fixed and apply a constant gain to drum edits.
    """
    if not np.isfinite(mix_gain) or mix_gain <= 0 or not 0 <= tolerance < 32768:
        raise ValueError('Invalid gain or tolerance')
    files = [wavfile.read(Path(p), mmap=True) for p in (*before, *after)]
    rate, first = files[0]
    if first.ndim != 2 or first.shape[1] != 2 or not len(first):
        raise ValueError('Nonempty stereo required')
    if any(r != rate or x.dtype != np.int16 or x.shape != first.shape for r,x in files):
        raise ValueError('Unaligned WAVs or unsupported format')
    spans = [(round(a*rate/1000), round(b*rate/1000)) for a,b in windows]
    if any(not 0 <= a < b <= len(first) for a,b in spans):
        raise ValueError('Invalid edit range')
    changed = set()
    for start in range(0, len(first), rate):
        d0,m0,d1,m1 = (x[start:start+rate].astype(np.int32) for r,x in files)
        if max(np.abs(d1).max(), np.abs(m1).max()) >= 32767:
            raise ValueError('Full-scale output')
        delta = d1-d0
        mix = m1-m0
        if np.max(np.abs(mix-delta*mix_gain)) > tolerance:
            raise ValueError('Unexpected mix delta')
        mask = np.zeros(len(delta), dtype=bool)
        for i,(a,b) in enumerate(spans):
            lo,hi = max(0,a-start), min(len(mask),b-start)
            if lo < hi:
                mask[lo:hi] = True
                if delta[lo:hi].any():
                    changed.add(i)
        if delta[~mask].any() or mix[~mask].any():
            raise ValueError('Unexpected edit outside approved ranges')
    if len(changed) != len(spans):
        raise ValueError('Unchanged edit window')
    return len(first)/rate
