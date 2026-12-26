"""Find possible gaps in channel-10 drum MIDI using source attacks and recurring context."""
import argparse
import json
import mido
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

LANES = ('kick', 'snare', 'tom', 'cymbal')
PITCHES = ({35, 36}, {37, 38, 40}, {41, 43, 45, 47, 48, 50},
           {21, 24, 25, 42, 44, 46, 49, 51, 52, 53, 55, 57, 59, 60})
RADIUS = 1200
STEP = 20


def midi_events(path):
    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError('Synchronous MIDI required')
    time = 0.
    rows = []
    for msg in midi:
        time += msg.time
        if msg.type == 'note_on' and msg.velocity and msg.channel == 9:
            for lane, pitches in enumerate(PITCHES):
                if msg.note in pitches:
                    rows.append((round(time * 1000), lane))
    return rows


def bands(path):
    rate, x = wavfile.read(path)
    if rate < 32000 or x.ndim != 2 or x.shape[1] != 2 or len(x) < rate:
        raise ValueError('Use stereo WAV of at least one second at 32 kHz or above')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite recording')
    x = x.astype('f')
    edges = np.rint(np.arange(int(len(x)*1000/rate)+1)*rate/1000).astype(int)
    result = []
    for side, lo, hi in [(False, 35, 90), (False, 245, 480), (True, 75, 170),
                         (True, 5800, 14500)]:
        v = x[:, 0] - x[:, 1] if side else x[:, 0] + x[:, 1]
        filt = signal.butter(3, (lo, hi), btype='bandpass', fs=rate, output='sos')
        power = signal.sosfilt(filt, v[:edges[-1]])**2
        e = np.add.reduceat(power, edges[:-1]) / np.diff(edges)
        e = ndimage.gaussian_filter1d(e, 5 if hi < 200 else 2)
        result.append(10*np.log10(e.clip(1e-14)))
    return np.column_stack(result)


def candidates(source, clean, render, rows):
    if not source.shape == clean.shape == render.shape:
        raise ValueError('Expected aligned WAVs of equal duration')
    # Normalize per band for kit and mastering differences.
    def normalize(x):
        return x - np.percentile(x, 99, axis=0)
    src, pre, kit = map(normalize, (source, clean, render))
    result = []
    for lane, lag in enumerate((20, 7, 18, 5)):
        existing = np.array([t for t, k in rows if k == lane])
        a = np.minimum(src[:, lane], pre[:, lane])
        def attack(v):
            return v - np.roll(ndimage.uniform_filter1d(v, 25, mode='nearest'), 24)
        rise = np.minimum(attack(src[:, lane]), attack(pre[:, lane]))
        peaks = signal.find_peaks(a + .45*rise.clip(0, 20), distance=70, prominence=4)[0]
        for p in peaks:
            t = int(p)-lag
            if t < RADIUS or t+RADIUS >= len(a) or np.any(abs(existing-t) <= 55):
                continue
            if a[p] < -12 or rise[p] < 5:
                continue
            region = slice(t-4, t+46)
            gap = a[region].max() - kit[region, lane].max()
            if gap >= 3:
                result.append((t, lane, round(float(gap), 2)))
    return sorted(result)


def fingerprints(rows, centers, stretch=1.):
    """Keep the surrounding performance. Mask the center before smoothing."""
    frames = RADIUS // STEP
    matrix = np.zeros((len(centers), 4, frames*2+1), dtype='f')
    if rows:
        times, lanes = np.asarray(rows, dtype=int).T
        for i, t in enumerate(centers):
            lo, hi = np.searchsorted(times, [t-RADIUS, t+RADIUS])
            offsets = times[lo:hi]-t
            bins = np.rint(offsets * stretch / STEP).astype(int)
            use = (abs(offsets) >= 75) & (abs(bins) <= frames)
            matrix[i, lanes[lo:hi][use], bins[use]+frames] = 1
    matrix = ndimage.gaussian_filter1d(matrix, 1.25, axis=2)
    matrix[:, 3] *= .76
    matrix = matrix.reshape(len(centers), 4*(2*frames+1))
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


def compare(rows, queries, duration):
    rows = sorted(rows)
    if not rows or not queries or duration < 6*RADIUS:
        return []
    # Search all positions, including rests. No beat grid or presumed tempo.
    centers = np.arange(RADIUS, duration-RADIUS, STEP)
    bank = fingerprints(rows, centers)
    times = np.asarray([t for t, k in rows])
    result = []
    for first in range(0, len(queries), 64):
        batch = queries[first:first+64]
        anchors = np.array([t for t, _, _ in batch])
        sim = np.maximum.reduce([fingerprints(rows, anchors, s) @ bank.T
                                 for s in (.96, 1., 1.04)])
        for (t, lane, gap), scores in zip(batch, sim):
            if np.sum((abs(times-t) < RADIUS) & (abs(times-t) >= 75)) < 6:
                continue
            scores[abs(centers-t) < 2*RADIUS] = 0
            peers = []
            for _ in range(5):
                idx = int(scores.argmax())
                if scores[idx] < .72:
                    break
                u = int(centers[idx])
                vote = any(k == lane and abs(v-u) <= 40 for v, k in rows)
                peers.append(dict(ms=u, similarity=round(float(scores[idx]), 3), hit=vote))
                scores[abs(centers-u) < 2*RADIUS] = 0
            votes = sum(p['hit'] for p in peers)
            if votes >= 2 and votes/len(peers) >= .75:
                result.append(dict(ms=t, lane=LANES[lane], gap_db=gap, peers=peers))
    return result


def audit(source, cleaned, rendered, rows):
    findings = compare(rows, candidates(source, cleaned, rendered, rows), len(source))
    for f in findings:
        t = f['ms']
        j = LANES.index(f['lane'])
        positions = [peer['ms'] for peer in f['peers'] if peer['hit']]
        def relative(x, index):
            reference = np.median([x[u-30:u+65, index].max() for u in positions])
            return float(x[t-5:t+45, index].max()-reference)
        gap = min(relative(x, j) for x in (source, cleaned))
        f['peer_db'] = round(gap, 2)
        # A ringing tom can light up both snare and cymbal bands. A bass
        # decay near another kick can mimic a fresh onset.
        if gap < -7:
            reason = 'weak compared with repeats'
        elif j in (1, 3) and relative(source, 2) > 4:
            reason = 'possible tom overlap'
        elif j == 0 and any(k == 0 and 0 < t-u < 100 for u, k in rows):
            reason = 'possible kick decay'
        else:
            reason = 'supported'
        f['status'] = reason
    return findings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('render')
    parser.add_argument('midi')
    parser.add_argument('--preclean')
    args = parser.parse_args()
    x = bands(args.source)
    y = bands(args.preclean) if args.preclean else x
    print(json.dumps(audit(x, y, bands(args.render), midi_events(args.midi)), indent=2))
