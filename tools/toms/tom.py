"""Offline stereo tom audit. Condition on a partial, time-aligned drum transcription."""
from math import gcd
import argparse
import json
import mido
import numpy as np
from scipy import signal
from scipy.io import wavfile

TOMS = (41, 43, 45, 47, 48, 50)
STEP = 5  # milliseconds


def read_notes(path):
    elapsed = 0.0
    rows = []
    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError('Expected synchronous MIDI')
    for msg in midi:
        elapsed += msg.time
        if msg.type == 'note_on' and msg.velocity and msg.channel == 9:
            rows.append((round(elapsed * 1000), msg.note, msg.velocity))
    return rows


def spectrum(path):
    """Measure low stereo difference resonances at 5 ms intervals."""
    rate, data = wavfile.read(path)
    if len(data) == 0 or rate < 8000 or data.ndim != 2 or data.shape[1] != 2:
        raise ValueError('Expected a stereo WAV at 8 kHz or above')
    side = data[:, 0].astype(float) - data[:, 1]
    if not np.isfinite(side).all():
        raise ValueError('Invalid audio samples')
    factor = gcd(rate, 1000)
    # Two independent stick-attack bands disambiguate close strikes sharing one decay.
    transients = []
    for lo, hi in [(450, 1200), (1300, 3600)]:
        filt = signal.butter(2, (lo, hi), btype="bandpass", fs=rate, output="sos")
        attack = abs(signal.sosfilt(filt, side))
        curve = signal.resample_poly(attack, 1000 // factor, rate // factor)
        transients.append(20 * np.log10(np.max(np.pad(curve, (0, 5 - len(curve) % 5))
                            .reshape(-1, 5), axis=1).clip(1e-12)))
    side = signal.resample_poly(side, 1000 // factor, rate // factor)
    side /= max(np.max(abs(side)), 1e-12)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(side, (45, 45)), 90)[::STEP]
    mag = abs(np.fft.rfft(frames * np.hanning(90), n=200, axis=1))
    return np.column_stack([20 * np.log10(mag[:, 12:45].clip(1e-7)), *transients])


def calibrate(spec, rows):
    """Estimate resonance and level for lanes with enough aligned hits."""
    profiles = {}
    spec = spec[:, :33]
    background = np.percentile(spec, 95, axis=0)
    for note in TOMS:
        times = [round(t / STEP) for t, k, v in rows if k == note and 0 <= t < len(spec)*STEP-90]
        if len(times) < 3:
            continue
        training = np.array([spec[i+5:i+16].max(axis=0) for i in times])
        typical = np.median(training, axis=0)
        contrast = typical - background
        index = int(np.argmax(typical + 0.45 * contrast))
        freq = 60 + index * 5
        if contrast[index] >= 5:
            profiles[note] = dict(hz=freq, reference=float(typical[index]))
    return profiles


def search(spec, profiles, rows=()):
    """Scan with a calibrated kit. Suppress notes already present in the draft."""
    proposals = []
    for note, profile in profiles.items():
        freq = profile['hz']
        known = np.array([t for t, k, v in rows if k == note])
        power = spec[:, (freq - 60) // 5]
        # A short roll can occupy most of the window. Cap the noise estimate.
        threshold = np.clip(np.percentile(power, 95) + 3,
                            profile['reference'] - 6, profile['reference'] - 3)
        peaks = signal.find_peaks(power, height=threshold, distance=13, prominence=4)[0]
        for t in known:
            # Require a fresh broadband attack AND a resonating tom in its aftermath.
            for i in range(max(6, round(t / STEP) + 10), min(len(power)-10, round(t / STEP)+20)):
                if np.any(abs(known-i*STEP) <= 40):
                    continue
                rise = spec[i:i+2, -2:].max(0) - np.median(spec[i-5:i-1, -2:], axis=0)
                strength = power[i+3:i+10].max() - threshold
                if min(rise) >= 6 and strength > 2:
                    proposals.append(dict(ms=i * STEP, note=note, hz=freq,
                                          margin=round(float(strength), 2)))
                    break
        for p in peaks:
            start = max(0, p - 18)
            # A deep trough separates an attack from a previous ringing note.
            if power[start] >= power[p] - 9:
                trough = start + int(np.argmin(power[start:p]))
                if power[p] - power[trough] >= 13:
                    start = trough
            onset = start + int(np.argmax(power[start:p+1] >= power[p] - 9))
            # Prefer a distinct stick transient to the slower resonance threshold.
            for i in sorted(range(max(6, onset-6), min(p, onset+10)),
                            key=lambda frame: abs(frame-onset)):
                rise = spec[i:i+2, -2:].max(0) - np.median(spec[i-5:i-1, -2:], axis=0)
                if min(rise) >= 6:
                    onset = i + 1
                    break
            ms = int(onset * STEP)
            if np.any((ms - known >= -40) & (ms - known <= 95)):
                continue
            margin = float(power[p] - threshold)
            proposals.append(dict(ms=ms, note=note, hz=freq, margin=round(margin, 2)))
    kept = []
    for hit in sorted(proposals, key=lambda x: -x['margin']):
        if any(abs(h['ms'] - hit['ms']) <= 40 for h in kept):
            continue
        kept.append(hit)
    return sorted(kept, key=lambda x: x['ms'])


def recognize(spec, rows):
    profiles = calibrate(spec, rows)
    return profiles, search(spec, profiles, rows)


def audit(source, rows, preclean=None):
    """Return review candidates. A second pass is corroboration, not ground truth."""
    profiles, hits = recognize(spectrum(source), rows)
    if preclean is not None:
        _, other = recognize(spectrum(preclean), rows)
        for hit in hits:
            hit['corroborated'] = any(
                h['note'] == hit['note'] and abs(h['ms'] - hit['ms']) <= 25
                for h in other
            )
    return {'profiles': profiles, 'candidates': hits}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('midi')
    parser.add_argument('--preclean')
    args = parser.parse_args()
    print(json.dumps(audit(args.source, read_notes(args.midi), args.preclean), indent=2))
