"""One-to-one scoring for local controlled edits."""
import argparse
from collections import Counter
import json
from pathlib import Path


def score(targets, events, tolerance=40):
    """Match same-type events in time order. Each target and alert count at most once."""
    if tolerance < 0:
        raise ValueError('Negative tolerance')
    result = {}
    for kind in sorted({h['kind'] for h in targets + events}):
        expected = sorted((h['ms'], h.get('note', 0)) for h in targets if h['kind'] == kind)
        actual = sorted(h['ms'] for h in events if h['kind'] == kind)
        hits = Counter()
        i = j = 0
        while i < len(expected) and j < len(actual):
            time, note = expected[i]
            offset = actual[j] - time
            if abs(offset) <= tolerance:
                hits[note] += 1
                i += 1
                j += 1
            elif offset < 0:
                j += 1
            else:
                i += 1
        counts = Counter(n for t, n in expected)
        result[kind] = dict(targets=len(expected), found=sum(hits.values()),
                            extra=len(actual)-sum(hits.values()),
                            lanes={n: [hits[n], counts[n]] for n in counts})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', type=Path)
    parser.add_argument('alerts', type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.targets.read_text()),
                           json.loads(args.alerts.read_text())), indent=2))
