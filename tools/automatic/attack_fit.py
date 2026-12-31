"""M38 offline review. Compare detailed and smoothed cymbal attacks."""
from dataclasses import dataclass

import numpy as np

from . import strikes, wash
from .instrument_audit import group


@dataclass(frozen=True)
class Kit:
    pitch: list
    detail: tuple
    smooth: tuple
    anchor: tuple
    short: frozenset


def _blur(x):
    """Three-frame smoothing along the penultimate (time) dimension."""
    z = np.pad(x, [(0, 0)] * (x.ndim-2) + [(1, 1), (0, 0)], mode='edge')
    return .5*x + .25*(z[..., :-2, :] + z[..., 2:, :])


def _smooth_design(matrix):
    # Preserve the measured decay. Pool spectral shape over that decay to
    # reduce the influence of a particular noise realization on each bin.
    frames = int((strikes._STEPS >= -5).sum())
    x = matrix.T.reshape(matrix.shape[1], frames, -1)
    tone = x.sum(axis=1)
    tone /= np.maximum(np.linalg.norm(tone, axis=1, keepdims=True), 1e-10)
    envelope = np.linalg.norm(x, axis=2, keepdims=True)
    smoothed = _blur(.5*x + .5*envelope*tone[:, None, :])
    result = smoothed.reshape(matrix.shape[1], -1).T
    return result / np.maximum(np.linalg.norm(result, axis=0), 1e-10)


def _short_voices(bank, labels):
    # A short reference can fit the front of a much longer cymbal.
    # Require consistent evidence across the available dynamics.
    ratios = {}
    for (note, _), (_, _, x) in bank.items():
        name = group(note, labels)
        if name in ('kick', 'snare', 'unknown') or name.startswith('tom-') or len(x) < 7680:
            continue
        head = np.linalg.norm(x[:1920])
        if head > 1e-7:
            ratios.setdefault(name, []).append(np.linalg.norm(x[1920:5760]) / head)
    return frozenset(k for k, values in ratios.items() if np.median(values) < .4)


def prepare(bank, labels):
    base = strikes.prepare(bank, labels)
    pitch = [m for m in base if m[0] == 0]
    high = [m for m in base if m[0] == 1]
    if not high:
        return Kit(pitch, (), (), (), frozenset())
    _, keys, matrix, _ = high[0]
    # Offset only the reference attacks. Keep each offset block intact
    # for the M37 solver and retain the original quality checks.
    shifted = {k: (a, b, np.pad(x[:7680], ((192, 0), (0, 0))))
               for k, (a, b, x) in bank.items() if len(x) >= 7680}
    alt = []
    if any(np.std(x[:7680]) > 1e-7 for _, _, x in shifted.values()):
        alt = [m for m in strikes.prepare(shifted, labels) if m[0] == 1]
    phases = [(keys, matrix)]
    if alt:
        phases.append(([(t+4, k) for t, k in alt[0][1]], alt[0][2]))
    names = [entry for block, _ in phases for entry in block]
    full = np.column_stack([m for _, m in phases])
    soft = _smooth_design(matrix)
    return Kit(pitch, (names, full, full.T @ full),
               (keys, soft, soft.T @ soft), wash.prepare(bank, labels),
               _short_voices(bank, labels))


def _fit(model, target):
    keys, matrix, gram = model
    weights = strikes._solve(matrix, gram, target)
    residual = float(np.sqrt(max(0., 1 - weights @ np.einsum('ij,i->j', matrix, target))))
    raw = [(keys[j][0], keys[j][1], float(weights[j])) for j in np.flatnonzero(weights)]
    return raw, residual


def _fuse(detail, smooth, anchor, residual):
    """Only time-resolved candidates can survive. No anchor-only insertions."""
    uncertainty = float(np.clip((residual - .18) / .12, 0., 1.))
    out = []
    strongest = {}
    for _, key, value in detail:
        strongest[key] = max(value, strongest.get(key, 0.))
    for t, key, value in detail:
        if key in ('kick', 'snare', 'unknown') or key.startswith('tom-'):
            continue
        nearby = max((v for u, k, v in smooth if k == key and abs(t-u) <= 12), default=0.)
        score = value + .85 * uncertainty * (nearby - value)
        if abs(t) <= 12:
            level = anchor.get(key, 0.)
            if level > value:
                score += .8 * min(level-value, value) * (1 - .85*uncertainty)
            elif level < .08:
                score *= .88
        if value < strongest[key]:
            score = .6*score + .4*value
        if score > 0:
            out.append((t, key, float(score)))
    return out


def _discount_short(hits, short):
    for t, key, score in hits:
        if key in short:
            other = max((v for u, k, v in hits if k not in short and abs(t-u) <= 12),
                        default=0.)
            score -= .12 * max(other - score, 0.)
        if score > 0:
            yield t, key, score


def detect(kit, clip):
    """Return local (offset ms, family, strength) for the M37 review API."""
    return _detect(kit, clip, _pitch)


def _pitch(model, low, scale):
    raw, _ = _fit(model, strikes._target(low, 0, scale))
    return strikes._combine([x for x in raw if x[1].startswith('tom-')], .06)


def _detect(kit, clip, pitch_fit):
    if clip.shape != (15360, 2) or clip.dtype.kind != 'f' or not np.isfinite(clip).all():
        raise ValueError('Expected 320 ms of finite stereo float')
    low, high = strikes._features(clip)
    scale = max(np.linalg.norm(low), np.linalg.norm(high))
    if scale < 1e-7:
        return []
    hits = pitch_fit(kit.pitch[0][1:], low, scale) if kit.pitch else []
    if kit.detail:
        target = strikes._target(high, 1, scale)
        raw, residual = _fit(kit.detail, target)
        blurred = _blur(target.reshape(-1, high.shape[1])).ravel()
        blurred *= np.linalg.norm(target) / max(np.linalg.norm(blurred), 1e-10)
        soft, _ = _fit(kit.smooth, blurred)
        anchor, _ = wash.recognize(kit.anchor, clip)
        metal = _fuse(strikes._combine(raw, 0.), strikes._combine(soft, 0.), anchor, residual)
        hits.extend(_discount_short(metal, kit.short))
    return sorted(hits)
