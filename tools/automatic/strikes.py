"""Experimental local multivoice analysis of stereo 48 kHz audit windows."""
from bisect import bisect_left, insort
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

from .instrument_audit import group, reference_quality
from .recovery import validate
from .voices import TOM

# 8 ms hop, 80 ms pitched windows, 16 ms treble windows.
# Approximate addition between magnitude and power separately per band.
_POWER = (1.25, 1.5)
_HOP = 384
_OFFSETS = tuple(range(-8, 81, 8))
_STEPS = np.arange(-12, 16)


def _frames(x, width):
    indices = len(x)//2 + _STEPS*_HOP - width//2
    frames = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)[indices]
    return np.fft.rfft(frames*np.hanning(width), axis=2) / width


def _features(x):
    low = abs(_frames(x, 3840)[:, :, 4:29]).mean(axis=1)
    high = _frames(x, 768)[:, :, 48:256]
    # Retain channel balance as well as stereo difference energy.
    high = np.stack((high[:, 0], high[:, 1], (high[:, 0]-high[:, 1])*.7), axis=1)
    high = abs(high).reshape(len(_STEPS), 3, 13, 16).mean(axis=-1)
    return low, high.reshape(len(_STEPS), -1)


def prepare(bank, labels):
    """Average independent velocity shapes for each calibrated kit note."""
    models = _models(bank, labels)
    if not models:
        raise ValueError('Need reference samples')
    return models


def _models(bank, labels):
    """Return only bands with eligible reference samples."""
    for _, _, audio in bank.values():
        if audio.ndim != 2 or audio.shape[1] != 2 or not np.isfinite(audio[:7680]).all():
            raise ValueError('Expected finite stereo samples')
    quality = reference_quality(bank)
    profiles = {}
    for (n, _), (_, _, x) in sorted(bank.items()):
        if n in TOM and quality.get(n, 0.) <= .2:
            continue
        if len(x) < 7680 or np.std(x[:7680]) < 1e-7:
            continue
        clip = np.vstack((np.zeros((7680, 2)), x[:7680]))
        feats = _features(clip)
        scale = max(np.linalg.norm(z) for z in feats)
        for i, z in enumerate(feats):
            level = np.linalg.norm(z)
            if level > scale*.035:
                profiles.setdefault((i, n), []).append(z / level)
    models = []
    for i in (0, 1):
        keys, cols = [], []
        for (band, n), examples in profiles.items():
            if band != i:
                continue
            template = np.mean(examples, axis=0) ** _POWER[i]
            for offset in _OFFSETS:
                index = _STEPS - offset//8 - _STEPS[0]
                z = template[index.clip(0, len(template)-1)].copy()
                z[(index < 0) | (index >= len(template))] = 0.
                keys.append((offset, group(n, labels)))
                cols.append(z[_STEPS >= -5].ravel())
        if cols:
            matrix = np.column_stack(cols)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=0), 1e-10)
            models.append((i, keys, matrix, matrix.T @ matrix))
    return models


def _solve(matrix, gram, target):
    """Select a small active set, refitting all coefficients after each step."""
    corr = np.einsum('ij,i->j', matrix, target)
    active = []
    weights = np.zeros(len(corr))
    for _ in range(10):
        residual = corr - np.einsum('ij,j->i', gram, weights)
        residual[active] = -1
        j = int(residual.argmax())
        if residual[j] < .035:
            break
        active.append(j)
        weights[active] = nnls(matrix[:, active], target)[0]
    # Reconsider every identity at the anchor after removing delayed attacks.
    active = sorted(set(active).union(range(_OFFSETS.index(0), len(corr), len(_OFFSETS))))
    weights[active] = nnls(matrix[:, active], target)[0]
    return weights


def _target(x, i, scale):
    bg = np.median(x[_STEPS < -5], axis=0)
    fresh = np.maximum(x[_STEPS >= -5] ** _POWER[i] - bg**_POWER[i], 0.)
    target = fresh.ravel()
    # Bound normalization when the window is mostly a continuing tail.
    noise = np.linalg.norm((x[_STEPS < -5]) ** _POWER[i])
    target /= max(np.linalg.norm(target), (.05*scale)**_POWER[i], 1.15*noise)
    return target


def detect(models, clip):
    """Return (relative ms, family, strength) for candidate toms and cymbals."""
    if not models:
        raise ValueError('Need a prepared kit')
    if clip.shape != (15360, 2) or not np.isfinite(clip).all() or clip.dtype.kind != 'f':
        raise ValueError('Expected 320 ms of finite stereo')
    feats = _features(clip)
    scale = max(np.linalg.norm(x) for x in feats)
    if scale < 1e-7:
        return []
    hits = []
    for i, keys, matrix, gram in models:
        target = _target(feats[i], i, scale)
        weights = _solve(matrix, gram, target)
        for j in np.flatnonzero(weights):
            ms, name = keys[j]
            if name in ('kick', 'snare', 'unknown') or name.startswith('tom-') != (i == 0):
                continue
            hits.append((ms, name, float(weights[j])))
    return _combine(hits)


def _combine(hits, repeat_penalty=.12):
    """Pool neighboring bins for one family before judging repeated attacks."""
    out = []
    for family in sorted({h[1] for h in hits}):
        remaining = [(t, v) for t, key, v in hits if key == family]
        peak = 0.
        while remaining:
            center, _ = max(remaining, key=lambda p: p[1])
            cluster = [(t, v) for t, v in remaining if abs(t-center) <= 16]
            remaining = [(t, v) for t, v in remaining if abs(t-center) > 16]
            total = sum(v for t, v in cluster)
            offset = round(sum(t*v for t, v in cluster) / total)
            score = total - repeat_penalty * peak
            peak = max(peak, total)
            if score > 0:
                out.append((offset, family, score))
    return sorted(out)


def _near(times, ms, tolerance=16):
    i = bisect_left(times, ms-tolerance)
    return i < len(times) and times[i] <= ms+tolerance


def review(source, rows, labels, models, *, extra=(), protected=(), threshold=.30,
           detector=None):
    """List unmapped evidence only. Protected ranges use inclusive integer ms.

    Extra anchors can come from instrument_audit.scan. Boundary anchors without
    160 ms of context on each side are reported separately.
    """
    if detector is None:
        detector = detect
    rows = list(rows)
    validate(source, rows)
    if not models or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Need a prepared kit and a finite nonnegative threshold')
    ranges = list(protected)
    anchors = {int(t) for t, _, _ in rows}
    for t in extra:
        if not isinstance(t, (int, np.integer)) or not 0 <= t*48 < len(source):
            raise ValueError('Invalid extra anchor')
        anchors.add(int(t))
    for start, end in ranges:
        if not all(isinstance(t, (int, np.integer)) for t in (start, end)) or not 0 <= start <= end:
            raise ValueError('Invalid protected range')
    occupied = defaultdict(list)
    for t, note, _ in sorted(rows):
        occupied[group(note, labels)].append(int(t))
    proposals, skipped = [], []
    for anchor in sorted(anchors):
        i = 48*anchor
        if i < 7680 or i+7680 > len(source):
            skipped.append(anchor)
            continue
        for offset, family, strength in detector(models, source[i-7680:i+7680]):
            ms = anchor + offset
            if strength <= threshold or any(a-16 <= ms <= b+16 for a, b in ranges):
                continue
            proposals.append((strength, ms, family))
    kept = []
    for strength, ms, family in sorted(proposals, reverse=True):
        if not _near(occupied[family], ms):
            insort(occupied[family], ms)
            kept.append((ms, family, strength))
    return sorted(kept), skipped
