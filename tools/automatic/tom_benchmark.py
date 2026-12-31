"""Known shell interference, quiet tom and off-grid tuning probes for M39."""
from collections import Counter

import numpy as np
from scipy.signal import resample_poly

from . import attack_fit, strike_benchmark as benchmark, tom_guard
from .instrument_audit import group
from .voices import TOM


def trials(labels, sample, seed):
    rng = np.random.default_rng(seed)
    rates = (95, 97, 99, 101, 103, 105)
    for i, note in enumerate(sorted(TOM)):
        for j, rate in enumerate(rates):
            for mask in ((), (36,), (38,), (36, 38)):
                bed = sample(rng.choice(sorted(labels)))[9600:24960] * rng.uniform(.25, 1.)
                bed += rng.normal(0., .012, bed.shape)
                for n in mask:
                    shell = resample_poly(sample(n), rate, 100, axis=0)
                    benchmark._add(bed, shell, int(rng.integers(-4, 5)), 1.)
                lag = int(rng.integers(550, 1500))
                level = rng.uniform(.08, .27)
                mix = np.array([[rng.uniform(.85, 1.15), .17], [.17, rng.uniform(.85, 1.15)]])
                # Keep the interference identical across paired comparisons.
                start = (0, 27, 54)[(i+j) % 3]
                tom = sample(note)
                for kind, factor in [('control', None), ('shared', rate),
                                     ('independent', 200-rate)]:
                    strike = resample_poly(tom, factor, 100, axis=0) if factor else None
                    for gain in ((.2, .35, .5) if factor else (0.,)):
                        x = bed.copy()
                        truth = []
                        if factor:
                            benchmark._add(x, strike, start, gain)
                            truth.append((start, group(note, labels)))
                        x[lag:] += level*x[:-lag, ::-1]
                        yield kind, gain, x @ mix, truth


def jittered(labels, sample, seed):
    """Allow every individual hit to drift independently by up to 5.5%."""
    rng = np.random.default_rng(seed)
    metal, toms = sorted(labels), sorted(TOM)
    for i in range(600):
        x = sample(rng.choice(metal))[12000:27360] * rng.uniform(.1, 1.)
        truth = []

        def add(note, ms, gain):
            rate = int(rng.integers(945, 1056))
            y = resample_poly(sample(note), rate, 1000, axis=0)
            benchmark._add(x, y, ms, gain)
            if note not in (36, 38):
                truth.append((ms, group(note, labels)))

        for note, probability in ((36, .54), (38, .65)):
            if rng.random() < probability:
                add(note, int(rng.integers(-4, 5)), rng.uniform(.55, 1.3))
        if i % 3 == 0:
            kind = 'control'
        elif i % 3 == 1:
            kind = 'weak'
            add(rng.choice(toms), int(rng.integers(-3, 67)), rng.uniform(.18, .55))
        else:
            note = rng.choice(toms)
            add(note, 0, rng.uniform(.5, 1.))
            kind = 'mixed' if i % 2 else 'pair'
            pool = metal if kind == 'mixed' else [n for n in toms if n != note]
            add(rng.choice(pool), int(rng.integers(0, 75)), rng.uniform(.4, 1.))
        lag = int(rng.integers(320, 1777))
        x[lag:] += x[:-lag, ::-1] * rng.uniform(.05, .3)
        x += rng.normal(0, rng.uniform(.001, .025), x.shape)
        yield kind, 0, x, truth


def run(seed=49233, threshold=.15, *, make=benchmark.synthetic):
    bank, labels, sample = make(seed)
    kit = tom_guard.prepare(bank, labels)
    counts = Counter()
    for kind, gain, x, truth in trials(labels, sample, seed+1):
        a = attack_fit.detect(kit.base, x)
        b = tom_guard.detect(kit, x)
        if ([h for h in a if not h[1].startswith('tom-')] !=
                [h for h in b if not h[1].startswith('tom-')]):
            raise AssertionError('Changed cymbal evidence')
        for version, hits in [('M38', a), ('M39', b)]:
            found = [(t, key) for t, key, v in hits if key.startswith('tom-') and v > threshold]
            matches = benchmark._matches(truth, found, 12)
            counts[version, kind, gain, 'windows'] += 1
            counts[version, kind, gain, 'matched'] += len(matches)
            counts[version, kind, gain, 'extra'] += len(found)-len(matches)
            counts[version, kind, gain, 'flagged'] += int(bool(found))
    return counts


if __name__ == '__main__':
    for key, count in sorted(run().items()):
        print(key, count)
