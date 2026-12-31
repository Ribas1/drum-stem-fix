"""M36 read-only tom and cymbal evidence. Stereo 48 kHz, as in M34."""
import numpy as np
from scipy.optimize import nnls

from . import overlap
from .instrument_audit import features

# Interpolate between magnitude and power addition for overlapping attacks.
_POWER = 1.3


def _shell(name):
    return name in ('kick', 'snare') or name.startswith('tom-')


def prepare(bank, labels):
    """Reuse the M35 pitch dictionary and vary the treble decay of shells."""
    low, high = [], []
    for band, names, matrix in overlap.prepare(bank, labels):
        if band == 0:
            low.append((band, names, matrix))
            continue
        columns = list(matrix.T ** _POWER)
        keys = list(names)
        for j, name in enumerate(names):
            if name in ('kick', 'snare'):
                # Allow the noise component to fade faster or slower than
                # the calibration hit without changing its stereo spectrum.
                for slope in (.8, 1.25):
                    decay = np.repeat(slope ** np.arange(8), 32)
                    columns.append(columns[j] * decay)
                    keys.append(name)
        high.append((keys, np.column_stack(columns)))
    return low, high


def _tail(before):
    # Estimate the common decay over two windows three frames apart. Omit
    # the final 20 ms, which can include a slightly early new attack.
    rms = np.linalg.norm(before.reshape(8, -1), axis=1)
    ratio = np.median(rms[3:7]) / max(np.median(rms[:4]), 1e-8)
    slope = np.clip(ratio ** (1 / 3), .79, 1.)
    projected = before[1:7] * slope ** np.arange(7, 1, -1)[:, None, None]
    base = np.median(projected, axis=0)
    return base * slope ** np.arange(8)[:, None, None]


def _growth(previous, frames, threshold):
    # Require growth across several spectral bins. A single narrow peak
    # or a nearly silent channel should not open the broad gate.
    floor = np.maximum(previous + .1 * previous.mean(), 1e-8)
    rise = (frames.mean(axis=0) - previous) / floor
    broad = 5 * (np.quantile(rise, .9) - threshold)
    # A tonal bell can occupy one bin. Require sustained growth across
    # the three frames in that bin and a level above the preceding wash.
    stable = np.min(frames, axis=0)
    margin = (stable - 2 * previous) / max(np.linalg.norm(previous), 1e-8)
    narrow = 4 * (margin.max() - .15)
    return float(np.clip(max(broad, narrow), 0., 1.))


def _treble(models, pre, post):
    before, after = pre[1], post[1]
    fresh = np.maximum(after ** _POWER - _tail(before) ** _POWER, 0.)
    pitch = np.maximum(post[0] - .85 * np.median(pre[0], axis=0), 0.)
    # Same leakage floor as M35, compensating for the 4:1 FFT length ratio.
    scale = max(np.linalg.norm(fresh ** (1 / _POWER)), .015 * np.linalg.norm(pitch), 1e-8)
    target = fresh.ravel() / scale ** _POWER
    layers = []
    for keys, matrix in models:
        weights, error = nnls(matrix, target, maxiter=10 * len(keys))
        votes = {}
        for name, value in zip(keys, weights):
            votes[name] = votes.get(name, 0.) + float(value)
        layers.append((error, votes))

    residuals, votes = zip(*layers)
    w = np.exp(-5 * np.array(residuals))
    w /= w.sum()
    pooled = {k: float(sum(a * v.get(k, 0.) for a, v in zip(w, votes)))
              for k in sorted(set().union(*votes))}
    mask = sum(v for k, v in pooled.items() if _shell(k))
    attack, support = _support(before, after, pre[0], post[0], mask)
    scores = {}
    for key, vote in pooled.items():
        level = vote ** (1 / _POWER) * attack
        if key in ('kick', 'snare'):
            scores[key] = float(level)
        elif not _shell(key):
            scores[key] = float(max(level - .14 * mask, 0.) * support)
    return scores, float(w @ residuals)


def _support(before, after, pre_pitch, post_pitch, mask):
    previous = np.median(before[3:7], axis=0)
    attack = _growth(previous, after[:3], .12)
    # Ongoing tails fluctuate between adjacent frequency bins. Require
    # either broadband support or a rise well beyond that fluctuation.
    level = np.linalg.norm(after[:3]) / max(np.linalg.norm(before[4:7]), 1e-8)
    noise = np.median(abs(before[3:7] - previous), axis=0)
    excess = _growth(previous + 2 * noise, after[:3], .10)
    attack *= max(excess, np.clip((level - .86) * 5, 0., 1.))
    # Percussive bleed can trigger the first frame over a steady wash.
    # Check later frames when a pitched transient dominates the onset.
    pitch_jump = np.linalg.norm(post_pitch) / max(np.linalg.norm(pre_pitch), 1e-8)
    held = _growth(previous + noise, after[1:4], .12)
    trust = max(held, np.clip((level - .86) * 3, 0., 1.))
    attack *= 1 - np.clip(pitch_jump - 1., 0., 1.) * (1 - trust)
    sustain = _growth(previous, after[1:4], .10)
    ratio = np.linalg.norm(after[2:]) / max(np.linalg.norm(after[:2]), 1e-8)
    # Discount brief treble bursts only when a shell accounts for energy.
    support = 1 - min(2 * mask, 1.) * (1 - sustain * min(2 * ratio, 1.))
    return attack, support


def recognize(models, clip):
    """Return family coefficients and a diagnostic residual for audit.scan."""
    low, high = models
    if not low and not high:
        raise ValueError('Need a reference bank')
    if clip.shape != (15360, 2):
        raise ValueError('Need 160 ms before and after the strike')
    pre, post = map(features, np.split(clip, 2))
    if np.max(abs(clip[7680:])) < 1e-6:
        return {}, 0.
    scores, err = overlap.fit_bands(low, pre, post)
    if not high:
        return scores, err
    metal, high_err = _treble(high, pre, post)
    for k, value in metal.items():
        scores[k] = max(value, scores.get(k, 0.))
    return scores, float(np.hypot(err, high_err))
