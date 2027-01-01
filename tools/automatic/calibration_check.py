"""Reproduce the synthetic M40 fit and independent comparisons offline."""
from itertools import chain
import json

import numpy as np
from scipy.signal import resample_poly

from . import calibration, strike_benchmark as bench, tom_benchmark


def disturb(cases, seed):
    rng = np.random.default_rng(seed)
    for kind, delay, x, truth in cases:
        rate = int(rng.choice([96, 98, 102, 104]))
        start = round(7680*rate/100)
        y = resample_poly(x, rate, 100, axis=0)
        z = np.zeros_like(x)
        a, b = min(start, 7680), min(len(y)-start, 7680)
        z[7680-a:7680+b] = y[start-a:start+b]
        lag = int(rng.integers(550, 1540))
        z[lag:] += rng.uniform(.08, .27)*z[:-lag, ::-1]
        z = z @ np.array([[rng.uniform(.85, 1.15), .17], [.17, rng.uniform(.85, 1.15)]])
        z += rng.normal(0, .01, size=z.shape)
        yield kind, delay, z, [(round(t*rate/100), key) for t, key in truth]


def panel(seed):
    bank, labels, sample = bench.synthetic(seed)
    kit = calibration.tom_guard.prepare(bank, labels)
    cases = bench.trials(labels, sample, seed+1)
    if seed % 2:
        cases = disturb(cases, seed+2)
    for kind, delay, x, truth in chain(cases, tom_benchmark.jittered(labels, sample, seed+3)):
        yield kind, delay, truth, *calibration.observe(kit, x)


def compare(weights, rows, threshold=.30):
    """Count individual hits, extras, exact sets and matched second attacks."""
    counts = {}
    for kind, delay, truth, hits, high, low in rows:
        groups = ['all', 'low', 'tom', 'metal']
        if kind == 'repeat' and calibration.band(truth[0][1]) == 'metal':
            groups.append('repeated metal')
        if kind == 'metal' and delay == 0:
            groups.append('simultaneous metal')
        if kind == 'control':
            groups.append('control')
        for version, candidates in [('M39', hits), ('M40', calibration.rank(weights, hits, high, low))]:
            for group in groups:
                def use(key):
                    return group not in ('low', 'tom', 'metal') or calibration.band(key) == group
                ref = [(t, key) for t, key in truth if use(key)]
                pred = [(t, key) for t, key, v in candidates if v > threshold and use(key)]
                matches = bench._matches(ref, pred, 12)
                row = counts.setdefault(group, {}).setdefault(version, bench.Counter())
                row.update(cases=1, reference=len(ref), matched=len(matches),
                           extra=len(pred)-len(matches), second=int(1 in matches),
                           exact=int(len(matches) == len(pred) == len(ref)))
    return counts


if __name__ == '__main__':
    model = calibration.learn(chain(panel(40400), panel(40401)))
    print(json.dumps(model, indent=2))
    for seed in (40500, 40501):
        print(seed, json.dumps(compare(model, panel(seed)), indent=2))
