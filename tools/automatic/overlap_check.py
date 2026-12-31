"""Private matched-background checks for M34 through M36. No audio or MIDI output."""
from collections import Counter, defaultdict

import numpy as np

from . import instrument_audit as audit
from . import overlap, wash
from .voices import TOM


def _unit(x):
    rms = np.sqrt(np.mean(np.square(x, dtype=float)))
    if not np.isfinite(rms) or rms < 1e-7:
        raise ValueError('Need a non-silent reference')
    return x / rms


def _add(base, strike, offset, gain):
    start = 7680 + 48 * offset
    result = base.copy()
    view = result[start:start+7680]
    view += gain * strike[:len(view)]
    return result


def compare(bank, labels, velocity, backgrounds, threshold=.15, *, include_wash=False):
    """Leave a whole velocity out. Backgrounds yield (condition, 320 ms stereo).

    Use one calibrated kit per call. Normalize the background to RMS 1 unless
    silent. Each negative is shared by all targets in that background.
    """
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Expected a finite nonnegative threshold')
    train = {k: v for k, v in bank.items() if k[1] != velocity}
    models = [('M34', audit.pooled, audit.ensemble(train, labels)),
              ('M35', overlap.recognize, overlap.prepare(train, labels))]
    if include_wash:
        models.append(('M36', wash.recognize, wash.prepare(train, labels)))
    quality = audit.reference_quality(train)
    families = {'tom': set(), 'cymbal': set()}
    strikes = []
    for (note, layer), (_, _, audio) in sorted(bank.items()):
        if note in TOM and quality.get(note, 0.) <= .2:
            continue
        key = audit.group(note, labels)
        if key in ('unknown', 'kick', 'snare'):
            continue
        kind = 'tom' if note in TOM else 'cymbal'
        families[kind].add(key)
        if layer == velocity:
            if not any(n == note and len(ref[2]) >= 7680 for (n, _), ref in train.items()):
                raise ValueError('Held-out note has no training sample')
            if len(audio) < 7680:
                raise ValueError('Short held-out sample')
            strikes.append((kind, key, _unit(audio[:7680])))
    if not strikes:
        raise ValueError('No held-out target')
    totals = defaultdict(Counter)
    for condition, background in backgrounds:
        if background.shape != (15360, 2) or background.dtype.kind != 'f':
            raise ValueError('Expected 320 ms of stereo float')
        base = _unit(background) if np.any(background) else background
        for version, score, model in models:
            negative = score(model, base)[0]
            for kind, keys in families.items():
                if keys:
                    c = totals[version, condition, kind]
                    c['controls'] += 1
                    c['active_controls'] += int(any(negative.get(k, 0.) > threshold for k in keys))
            for kind, key, strike in strikes:
                c = totals[version, condition, kind]
                for offset in (-8, 0, 8):
                    for gain in (.3, .7, 1.):
                        mixture = _add(base, strike, offset, gain)
                        positive = score(model, mixture)[0]
                        target = positive.get(key, 0.)
                        rival = max((positive.get(k, 0.) for k in families[kind] - {key}),
                                    default=0.)
                        # A second simultaneous target can be quieter than
                        # the original voice. Rank score changes separately.
                        delta = target - negative.get(key, 0.)
                        rival_delta = max((positive.get(k, 0.) - negative.get(k, 0.)
                                           for k in families[kind] - {key}), default=0.)
                        c['delta_first'] += int(delta > max(rival_delta, threshold))
                        c['trials'] += 1
                        c['first'] += int(target > rival)
                        c['active'] += int(target > threshold)
                        c['new_first'] += int(target > max(rival, threshold)
                                              and negative.get(key, 0.) <= threshold)
    if not totals:
        raise ValueError('No backgrounds')
    return dict(totals)


def reference_matches(bank, minimum=.995):
    """Report highly correlated aligned references, including velocity reuse.

    Keys are (note, velocity). A match can indicate an alias or an invalid
    holdout. Inspect these before scoring. No labels are changed or dropped.
    """
    if not 0 < minimum <= 1:
        raise ValueError('Expected correlation in (0, 1]')
    keys, vectors = [], []
    for key, (_, _, audio) in sorted(bank.items()):
        if len(audio) < 7680:
            continue
        x = np.asarray(audio[:7680], dtype=float)
        if x.shape != (7680, 2) or not np.isfinite(x).all():
            raise ValueError('Expected finite stereo samples')
        x = x - x.mean(axis=0)
        norm = np.linalg.norm(x)
        if norm < 1e-7:
            continue
        vectors.append(x.ravel() / norm)
        keys.append(key)
    if not keys:
        return []
    design = np.stack(vectors)
    corr = np.clip(design @ design.T, -1., 1.)
    return [(keys[i], keys[j], float(corr[i, j]))
            for i, j in zip(*np.where(np.triu(abs(corr), 1) >= minimum - 1e-12))]
