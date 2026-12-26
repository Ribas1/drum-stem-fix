"""Review aligned source and kit renders without modifying the performance."""
import argparse
import json
import mido
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

METAL = {21, 24, 25, 42, 44, 46, 49, 51, 52, 53, 55, 57, 59, 60}


def read_notes(path):
    t = 0.
    notes = []
    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError('Synchronous drum MIDI required')
    for msg in midi:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity and msg.channel == 9:
            notes.append((round(t * 1000), msg.note))
    return notes


def envelopes(path):
    rate, x = wavfile.read(path)
    if rate < 32000 or x.ndim != 2 or x.shape[1] != 2 or len(x) < rate:
        raise ValueError('Expected at least one second of stereo audio at 32 kHz or higher')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite recording')
    x = x.astype(np.float32)
    edges = np.rint(np.arange(int(len(x)*1000/rate)+1)*rate/1000).astype(int)
    bands = []
    for side, lo, hi in [(False, 1600, 4800), (False, 6000, 14800), (True, 6000, 14800)]:
        v = (x[:, 0] - x[:, 1]) if side else (x[:, 0] + x[:, 1])
        filt = signal.butter(3, [lo, hi], btype='bandpass', fs=rate, output='sos')
        power = signal.sosfilt(filt, v)**2
        e = np.add.reduceat(power[:edges[-1]], edges[:-1]) / np.diff(edges)
        bands.append(ndimage.gaussian_filter1d(e, 2))
    body, mid, width = bands
    data = np.column_stack([body, mid, width, mid+width])
    ref = np.percentile(mid+width, 97)
    if ref <= 0:
        return np.full_like(data, -90.)
    return 10*np.log10((data/ref).clip(1e-9))


def review(source, cleaned, rendered, notes):
    """Inputs are aligned millisecond envelopes. Positive gaps mean a quieter render."""
    if source.shape != rendered.shape or source.shape != cleaned.shape:
        raise ValueError('Align the audio and match durations before evaluation')
    metal = sorted({t for t, n in notes if n in METAL})
    snare = np.array([t for t, n in notes if n in (37, 38, 40)])
    events = []
    # The weaker of two directional differences must support the same change.
    def gap(a, b):
        return np.sign(a) * np.minimum(abs(a), abs(b)) * (a*b > 0)

    delta = gap(source-rendered, cleaned-rendered)
    diff = .55*delta[:, 2] + .45*delta[:, 3]
    src = np.minimum(source, cleaned)
    active = (src[:, 3] > -20) & (rendered[:, 3] > -20)
    different = bool(active.any() and np.median(abs(diff[active])) > 2.5)
    for i, t in enumerate(metal):
        if t < 50 or t+100 >= len(src):
            continue
        end = min(t+155, metal[i+1]-10 if i+1 < len(metal) else len(src))
        attack = np.mean(diff[t+3:t+33])
        decay = np.median(diff[t+55:end]) if end-t >= 105 else 0
        # Stereo ambience often returns after a snare without a new stick transient.
        delayed = np.any((t-snare >= 55) & (t-snare <= 115))
        def rise(a, j):
            return a[t:t+20,j].max() - a[t-30:t-8,j].mean()
        rebound = (delayed and min(rise(a, 2) for a in (source, cleaned)) > 8
                   and max(rise(a, 0) for a in (source, cleaned)) < 4)
        if different:
            # Kit colour and stereo placement can dominate attack differences.
            if rebound and attack < -1:
                kind = 'late accent'
            elif abs(decay) >= 11 and abs(decay-attack) >= 8 and decay*(decay-attack) > 0:
                kind = 'short sustain' if decay > 0 else 'long sustain'
            else:
                continue
        elif attack < -5 and (rebound or decay < -4 or attack < -10):
            kind = 'extra strike'
        elif rebound and attack < -1:
            kind = 'late accent'
        elif abs(decay) >= 3 and abs(decay-attack) >= 2.5 and decay*(decay-attack) > 0:
            kind = 'short sustain' if decay > 0 else 'long sustain'
        else:
            continue
        events.append(dict(ms=int(t), kind=kind, attack_db=round(float(attack), 2),
                           tail_db=round(float(decay), 2) if end-t >= 105 else None))

    # Look for unexplained bright attacks even at times occupied by another drum.
    side = src[:, 2]
    onset = side - np.roll(ndimage.uniform_filter1d(side, 24), 19)
    advantage = ndimage.uniform_filter1d(diff, 24)
    evidence = np.minimum(onset, 18) + np.clip(advantage, 0, 15)
    if different:
        # Locate sustained treble deficits, even when the missing event has no MIDI anchor.
        mask = (src[:, 3] > -10) & (delta[:, 3] > 9)
        spans = ndimage.uniform_filter1d(mask.astype(float), 180) > .72
        for sl, in ndimage.find_objects(ndimage.label(spans)[0]):
            if sl.stop-sl.start < 350:
                continue
            t = (sl.start+sl.stop)//2
            if any(abs(h['ms']-t) < 225 for h in events):
                continue
            events.append(dict(ms=t, kind='sustain gap', start=sl.start, end=sl.stop,
                               tail_db=round(float(np.median(delta[sl, 3])), 2)))
        return sorted(events, key=lambda e: e['ms'])

    for p in signal.find_peaks(evidence, height=7, distance=60, prominence=3)[0]:
        t = int(p)-6
        if t < 50 or t+65 >= len(src) or any(abs(u-t) <= 55 for u in metal):
            continue
        attack = np.mean(diff[t+3:t+35])
        tail = np.median(diff[t+35:t+65])
        if attack - np.median(diff[t-45:t-12]) >= 2.5 and attack >= 3 and onset[p] > 2 and (side[p] > -24 or tail > 7):
            events.append(dict(ms=t, kind='missing strike', attack_db=round(float(attack), 2)))
    return sorted(events, key=lambda e: e['ms'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('render')
    parser.add_argument('midi')
    parser.add_argument('--preclean')
    args = parser.parse_args()
    x = envelopes(args.source)
    y = envelopes(args.preclean) if args.preclean else x
    print(json.dumps(review(x, y, envelopes(args.render), read_notes(args.midi)), indent=2))
