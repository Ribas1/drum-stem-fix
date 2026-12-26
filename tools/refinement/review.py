"""Offline assessment of a drum draft. Times are integer milliseconds."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

BANDS = [(35, 90), (90, 147), (148, 245), (245, 480), (500, 1500),
         (1700, 4800), (5200, 9400), (9500, 15500)]
KICKS = {35, 36}
SNARES = {37, 38, 40}


def envelope(path):
    rate, x = wavfile.read(path)
    if rate != 48000 or x.ndim != 2 or x.shape[1] != 2 or len(x) < rate:
        raise ValueError('Expected stereo 48 kHz WAV, at least one second')
    if x.dtype.kind not in 'if' or not np.isfinite(x).all():
        raise ValueError('Use finite float or signed PCM')
    mono = x.mean(axis=1, dtype=float)
    if x.dtype.kind == 'i':
        mono /= 2 ** (8*x.dtype.itemsize - 1)
    result = []
    for i, bounds in enumerate(BANDS):
        sos = signal.butter(3, bounds, btype='bandpass', fs=rate, output='sos')
        a = signal.sosfilt(sos, mono[:len(mono)//48*48])
        power = np.mean(a.reshape(-1, 48)**2, axis=1)
        smooth = ndimage.gaussian_filter1d(power, 5 if i < 3 else 2)
        result.append(10*np.log10(smooth.clip(1e-12)))
    return np.column_stack(result).astype('f')


def attack(a, t):
    peak = a[t-5:t+33].max(axis=0)
    return peak, peak - a[t-42:t-12].mean(axis=0)


def soft_snare(inputs, t, peer_db):
    # Compare upper body to kick harmonics and check for a noisy transient.
    if not -12 <= peer_db <= -3:
        return False
    for a in inputs:
        peak, rise = attack(a, t)
        if peak[3]-peak[1] < -10 or rise[3] < 9 or rise[4] < 6 or rise[5] < 4:
            return False
    return True


def kick_state(inputs, t):
    # A bass crest alone, or a cymbal click over a ringing kick, is insufficient.
    def renewed(a):
        pk, r = attack(a, t)
        fast = a[t:t+18].max(axis=0) - a[t-18:t-4].mean(axis=0)
        # Closely spaced doubles can retain bass from the previous note.
        bass = pk[1] > pk[3] and pk[0] > pk[2]
        slow = r[1] >= 7 and r[4] >= 5 and r[5] >= 5 and r[0] >= 3
        click = fast[1] >= 3 and fast[4] >= 6 and fast[5] >= 8 and r[0] >= 2
        masked = (pk[1]-pk[3] >= 6 and fast[4] >= 7 and fast[5] >= 10
                  and r[0] >= 0 and r[1] >= 1)
        return bass and (slow or click or masked)
    peaks = [attack(a, t)[1] for a in inputs]
    if all(renewed(a) for a in inputs):
        return 'renewed attack'
    if all(r[4] < 3 and r[5] < 3 for r in peaks):
        return 'likely decay'
    return 'uncertain'


def decay(a, t):
    high = a[t:t+355, 6:8].mean(axis=1)
    early = high[20:75].mean()
    return np.array([high[i:j].mean()-early for i,j in
                     [(105, 155), (195, 245), (290, 355)]])


def articulation(drop):
    if drop < -15:
        return 'closed'
    return 'partly open' if drop < -8 else 'open'


def hat(inputs, render, t, rows):
    # Only assess exposed tails. A new strike or pedal closure invalidates
    # the measurement, including a snare that can mimic a sustained hat.
    if any((35 < u-t < 360 and k not in KICKS) or (0 <= u-t <= 35 and k == 44) for u,k,v in rows):
        return None
    curves = np.array([decay(a, t) for a in inputs])
    d = curves.min(axis=0)
    gap = d[-1] - decay(render, t)[-1]
    if (np.max(np.ptp(curves, axis=0)) > 4 or d[-1] > 1 or
            np.max(np.diff(curves, axis=1)) > 3 or
            any(a[t+20:t+75, 6:8].mean() < -60 for a in inputs)):
        return None
    rise = min(a[t:t+40, 6:8].mean()-a[t-60:t-15, 6:8].mean() for a in inputs)
    kind = articulation(d[-1])
    return dict(ms=t, lane='hat', state=kind, drop_db=round(float(d[-1]), 2),
                gap_db=round(float(gap), 2),
                rise_db=round(float(rise), 2),
                extend=bool(rise >= 3 and d[-1] <= -2 and kind != 'closed' and gap >= 12 and d[0] >= -8))


def review(source, clean, render, rows, findings):
    if not source.shape == clean.shape == render.shape or source.shape[1] != 8:
        raise ValueError('Aligned eight-band envelopes required')
    inputs = (source, clean)
    result = []
    for f in findings:
        t = f['ms']
        if not 45 <= t < len(source)-45:
            continue
        if f['lane'] == 'snare':
            near = lambda group, radius: any(abs(u-t) <= radius and k in group
                                             for u,k,v in rows)
            peers = f['peers']
            votes = sum(p['hit'] for p in peers)
            ok = (near(KICKS, 22) and not near(SNARES, 55) and
                  not near({41, 43, 45, 47, 48, 50}, 45) and
                  votes >= 2 and votes >= .75*len(peers) and
                  f['gap_db'] >= 3 and f['status'] != 'possible tom overlap' and
                  soft_snare(inputs, t, f['peer_db']))
            result.append(dict(ms=t, lane='snare', suggest=bool(ok),
                               velocity=int(np.clip(round(110+4.6*f['peer_db']), 50, 90))))
        elif f['lane'] == 'kick':
            result.append(dict(ms=t, lane='kick', state=kick_state(inputs, t)))
    previous = None
    for t,k,v in sorted(rows):
        if k in KICKS:
            if previous is not None and 35 <= t-previous < 125 and 45 <= t < len(source)-45:
                result.append(dict(ms=t, lane='existing double', state=kick_state(inputs,t)))
            previous = t
        if k == 42 and 60 <= t < len(source)-355:
            item = hat(inputs, render, t, rows)
            if item:
                result.append(item)
    return sorted(result, key=lambda a:a['ms'])


def analyze(source, clean, render, midi):
    """Run on one aligned draft from the tools directory."""
    from grooves.context import audit, bands, midi_events
    import mido
    events = midi_events(midi)
    findings = audit(bands(source), bands(clean), bands(render), events)
    rows = []
    time = 0.
    for msg in mido.MidiFile(midi):
        time += msg.time
        if msg.type == 'note_on' and msg.velocity and msg.channel == 9:
            rows.append((round(time*1000), msg.note, msg.velocity))
    return review(envelope(source), envelope(clean), envelope(render), rows, findings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'clean', 'render', 'midi'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.source, args.clean, args.render, args.midi), indent=2))
