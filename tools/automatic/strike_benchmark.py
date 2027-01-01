"""Known-set overlap trials. No audio, MIDI, or annotation files required."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import wash, strikes
from .instrument_audit import group
from .voices import TOM
from .wash_benchmark import _METAL, _SHELLS, _sample


def synthetic(seed):
    rng = np.random.default_rng(seed)
    labels = {n: params[0] for n, params in _METAL.items()}
    bank = {(n, v): (None, None, _sample(rng, n, v))
            for n in (*_SHELLS, *_METAL) for v in (60, 110)}
    return bank, labels, lambda n: _sample(rng, n, rng.integers(74, 98))


def _add(x, strike, ms, gain):
    y = x[7680 + 48*ms:]
    n = min(len(strike), len(y))
    y[:n] += gain * strike[:n]


def trials(labels, sample, seed):
    rng = np.random.default_rng(seed)
    toms, metal = sorted(TOM), sorted(labels)
    for kind, pairs in [('tom', list(combinations(toms, 2))),
                        ('metal', list(combinations(metal, 2))),
                        ('mixed', [(t, c) for t in toms for c in metal])]:
        for i, (first, second) in enumerate(pairs):
            for delay in (0, 9, 27, 47, 69):
                for gain in (.4, .8):
                    a, b = (first, second) if rng.random() < .5 else (second, first)
                    start = int(rng.integers(-4, 5))
                    x = _scene(rng, sample, metal, i + delay + int(gain*10))
                    _add(x, sample(a), start, 1.)
                    _add(x, sample(b), start + delay, gain)
                    yield kind, delay, x, [(start, group(a, labels)),
                                          (start + delay, group(b, labels))]
    for n in toms + metal:
        for i in range(8):
            x = _scene(rng, sample, metal, i)
            start = int(rng.integers(-6, 7))
            _add(x, sample(n), start, .8)
            yield 'single', 0, x, [(start, group(n, labels))]
    for n in toms + metal:
        for delay in (35, 57, 73):
            for i, gain in enumerate((.5, 1.)):
                x = _scene(rng, sample, metal, i + delay)
                _add(x, sample(n), 0, 1.)
                _add(x, sample(n), delay, gain)
                key = group(n, labels)
                yield 'repeat', delay, x, [(0, key), (delay, key)]
    for i in range(100):
        yield 'control', 0, _scene(rng, sample, metal, i), []


def _scene(rng, sample, metal, index):
    # A previous cymbal contributes a tail across the entire observation.
    y = sample(rng.choice(metal))
    start = int(rng.integers(9000, 18000))
    x = y[start:start+15360].copy() * rng.uniform(.25, 1.0)
    if index % 4 in (1, 3):
        _add(x, sample(36), int(rng.integers(-5, 6)), 1.)
    if index % 4 in (2, 3):
        _add(x, sample(38), int(rng.integers(-5, 6)), 1.)
    return x


def observations(bank, labels, cases, *, include_attack=False, include_guard=False):
    if include_guard:
        from . import tom_guard
        guard = tom_guard.prepare(bank, labels)
    if include_guard or include_attack:
        from . import attack_fit
        attack = guard.base if include_guard else attack_fit.prepare(bank, labels)
    old = wash.prepare(bank, labels)
    new = strikes.prepare(bank, labels)
    for kind, delay, x, truth in cases:
        scores, _ = wash.recognize(old, x)
        baseline = [(0, k, v) for k, v in scores.items()
                    if k not in ('kick', 'snare', 'unknown')]
        row = kind, delay, truth, baseline, strikes.detect(new, x)
        if include_guard or include_attack:
            row += (attack_fit.detect(attack, x),)
        yield row + (tom_guard.detect(guard, x),) if include_guard else row


def _matches(truth, predicted, tolerance):
    """Maximize valid matches first, then minimize total absolute error."""
    if not truth or not predicted:
        return {}
    # A forbidden pair costs more than every valid timing error combined.
    bound = (1 + min(len(truth), len(predicted))) * (1 + tolerance)
    cost = np.full((len(truth), len(predicted)), bound, dtype=float)
    for i, (t, name) in enumerate(truth):
        for j, (u, candidate) in enumerate(predicted):
            if name == candidate and abs(t-u) <= tolerance:
                cost[i, j] = abs(t-u)
    rows, cols = linear_sum_assignment(cost)
    return {i: int(cost[i, j]) for i, j in zip(rows, cols) if cost[i, j] < bound}


def measure(rows, threshold=.15, tolerance=12, *, by_voice=False):
    """Compare local event sets. Report counts by scene or by voice."""
    if not np.isfinite(threshold) or threshold < 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Expected finite nonnegative threshold and tolerance')
    result = defaultdict(Counter)
    for kind, delay, truth, *versions in rows:
        if len(versions) not in (2, 3, 4):
            raise ValueError('Expected M36 and M37, optionally followed by M38 and M39')
        for version, candidates in zip(('M36', 'M37', 'M38', 'M39'), versions):
            found = [(t, name) for t, name, score in candidates if score > threshold]
            matches = _matches(truth, found, tolerance)
            if by_voice:
                for i, (_, key) in enumerate(truth):
                    c = result[version, key]
                    c['reference'] += 1
                    if i in matches:
                        c['matched'] += 1
                        c['error_ms'] += matches[i]
                for _, key in found:
                    result[version, key]['predicted'] += 1
                continue
            c = result[version, kind, delay]
            c['cases'] += 1
            c['reference'] += len(truth)
            c['predicted'] += len(found)
            c['matched'] += len(matches)
            c['error_ms'] += sum(matches.values())
            c['first'] += int(0 in matches)
            c['second'] += int(1 in matches)
            c['exact'] += int(len(matches) == len(truth) == len(found))
    return dict(result)


def run(seed=631, *, include_attack=False, include_guard=False):
    bank, labels, sample = synthetic(seed)
    return measure(observations(bank, labels, trials(labels, sample, seed+1),
                                include_attack=include_attack, include_guard=include_guard))


def review_check(seed=65283, threshold=.30, *, use_attack=False, use_guard=False,
                 use_calibration=False, make=synthetic):
    """Test omissions and protected intervals in a minute of irregular impulses."""
    bank, labels, sample = make(seed)
    if use_calibration:
        from . import calibration as detector
    elif use_guard:
        from . import tom_guard as detector
    elif use_attack:
        from . import attack_fit as detector
    else:
        detector = strikes
    models = detector.prepare(bank, labels)
    rng = np.random.default_rng(seed)
    source = np.zeros((48000*60, 2), dtype='f')
    rows, truth = [], []
    protected = [(0, 2000), (29000, 31000)]
    notes = sorted(labels) + sorted(TOM)

    def put(ms, note, gain):
        audio = sample(note)
        view = source[ms*48:ms*48+len(audio)]
        view += gain * audio[:len(view)]

    ms, i = 250, 0
    while ms < 59000:
        mask = int(rng.choice([36, 38]))
        put(ms, mask, .08)
        rows.append((ms, mask, 90))
        if i % 5:
            note = int(rng.choice(notes))
            put(ms, note, .065)
            rows.append((ms, note, 92))
            if i % 3:
                onset = ms + int(rng.choice([0, 8, 24, 44, 68]))
                target = int(rng.choice([n for n in notes if n != note]))
                put(onset, target, rng.uniform(.028, .075))
                if not any(a-16 <= onset <= b+16 for a, b in protected):
                    truth.append((onset, group(target, labels)))
        i += 1
        ms += int(rng.integers(100, 480))

    before, draft = source.copy(), rows.copy()
    if use_calibration:
        found, skipped = detector.review(source, rows, labels, models,
                                         threshold=threshold, protected=protected)
    else:
        found, skipped = strikes.review(source, rows, labels, models,
                                        threshold=threshold, protected=protected,
                                        detector=detector.detect)
    if not np.array_equal(source, before) or rows != draft:
        raise AssertionError('Review changed the source or draft')
    if any(a-16 <= t <= b+16 for t, _, _ in found for a, b in protected):
        raise AssertionError('Proposal inside a protected interval')
    matches = _matches(truth, [(t, key) for t, key, _ in found], 12)
    return dict(anchors=i, skipped=skipped, expected=len(truth), predicted=len(found),
                matched=len(matches), error_ms=sum(matches.values()))


if __name__ == '__main__':
    for key, counts in sorted(run().items()):
        print(key, dict(counts))
    print(review_check())
