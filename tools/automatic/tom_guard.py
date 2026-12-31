"""M39 opt-in review. Fit a shared tuning before proposing local toms."""
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.signal import resample_poly

from . import attack_fit, strikes


@dataclass(frozen=True)
class Kit:
    base: attack_fit.Kit
    alternatives: tuple
    split: tuple


def _alternatives(bank, labels, keys):
    # Fit the whole low band together. Allowing every tom to choose its
    # own detuning independently makes neighboring voices interchangeable.
    for rate in (96, 98, 102, 104):
        shifted = {}
        for key, (a, b, x) in bank.items():
            if len(x) < 7680 or np.std(x[:7680]) < 1e-7:
                continue
            y = resample_poly(x[:7680].astype(float), rate, 100, axis=0)
            shifted[key] = a, b, np.pad(y, ((0, max(0, 7680-len(y))), (0, 0)))
        # A marginal tom may fail calibration after shifting. Only compare
        # fits with the same eligible voices in the same order.
        for band, other, matrix, gram in strikes._models(shifted, labels):
            if band == 0 and other == keys:
                yield other, matrix, gram


def prepare(bank, labels):
    base = attack_fit.prepare(bank, labels)
    keys = base.pitch[0][1] if base.pitch else []
    if not any(k.startswith('tom-') for _, k in keys):
        return Kit(base, (), ())
    alternatives = tuple(_alternatives(bank, labels, keys))
    models = (base.pitch[0][1:],) + alternatives
    toms = np.array([k.startswith('tom-') for _, k in keys])
    split = []
    if any(k in ('kick', 'snare') for _, k in keys):
        for i, (_, matrix, _) in enumerate(models):
            variants = []
            for j, (_, other, _) in enumerate(models):
                if i != j:
                    mix = np.where(toms, other, matrix)
                    variants.append((keys, mix, mix.T @ mix))
            split.append(tuple(variants))
    return Kit(base, alternatives, tuple(split))


def _support(low):
    # Compare against frames wholly before the earliest possible attack.
    # Measure spectral growth so a fresh tom can still emerge under
    # a previous strike of comparable level in a different pitch range.
    background = np.median(low[strikes._STEPS < -5], axis=0)
    fresh = np.maximum(low[strikes._STEPS >= -2] - background, 0.)
    peak = np.linalg.norm(fresh, axis=1).max()
    rise = peak / max(np.linalg.norm(background), 1e-10)
    return float(np.clip((rise - .6) / .4, 0., 1.))


def _pitch(kit, model, low, scale):
    support = _support(low)
    if not support:
        return []
    target = strikes._target(low, 0, scale)
    raw, error = attack_fit._fit(model, target)
    # Prefer nominal tuning unless explained energy improves by 1.5 points.
    index, best = 0, error**2 - .015
    if best > 0:
        for i, alt in enumerate(kit.alternatives, 1):
            other, residual = attack_fit._fit(alt, target)
            if residual**2 < best:
                index, raw, error, best = i, other, residual, residual**2
    # Require evidence for both groups before relaxing the constraint.
    # Otherwise a displaced snare alone can recruit an adjacent tom.
    best = error**2 - .008
    shell = any(k in ('kick', 'snare') and v > .2 for _, k, v in raw)
    tom = any(k.startswith('tom-') and v > .08 for _, k, v in raw)
    if kit.split and best > 0 and shell and tom:
        for alt in kit.split[index]:
            other, residual = attack_fit._fit(alt, target)
            if residual**2 < best:
                raw, best = other, residual**2
    toms = [(t, key, score*support) for t, key, score in raw if key.startswith('tom-')]
    return strikes._combine(toms, .06)


def detect(kit, clip):
    """Use M38's treble fit unchanged and guard only the pitch proposals."""
    return attack_fit._detect(kit.base, clip, partial(_pitch, kit))
