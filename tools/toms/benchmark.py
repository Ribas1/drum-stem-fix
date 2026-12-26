"""Measure recovery of omitted notes on a user-supplied recording."""
import argparse
import json
from tom import TOMS, read_notes, recognize, spectrum


def score(targets, hits):
    """Match ordered, same-lane events once within 40 ms."""
    matches = []
    for lane in TOMS:
        expected = sorted(t for t, k in targets if k == lane)
        actual = sorted(h['ms'] for h in hits if h['note'] == lane)
        i = j = 0
        while i < len(expected) and j < len(actual):
            delta = actual[j] - expected[i]
            if abs(delta) <= 40:
                matches.append(delta)
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return dict(withheld=len(targets), matched=len(matches),
                extra=len(hits)-len(matches), errors_ms=matches)


def benchmark(spec, rows, folds):
    if folds < 2:
        raise ValueError('Use at least two folds')
    counters = {}
    groups = [[] for _ in range(folds)]
    for i, (_, k, _) in enumerate(rows):
        if k in TOMS:
            idx = counters.get(k, 0)
            groups[idx % folds].append(i)
            counters[k] = idx + 1
    results = []
    for group in groups:
        masked = set(group)
        draft = [row for i, row in enumerate(rows) if i not in masked]
        profiles, hits = recognize(spec, draft)
        result = score([rows[i][:2] for i in group], hits)
        result['calibrated_lanes'] = sorted(profiles)
        results.append(result)
    return dict(folds=results, unchanged_alerts=len(recognize(spec, rows)[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('midi')
    parser.add_argument('--folds', type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(benchmark(spectrum(args.source), read_notes(args.midi), args.folds)))
