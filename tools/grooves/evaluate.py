"""Measure standalone and incremental matches against omission labels."""
import argparse
from collections import Counter
import json
from pathlib import Path


def matches(truth, alerts, tolerance=40):
    """Match like families once each, in chronological order."""
    found = set()
    for lane in {t['lane'] for t in truth}:
        expected = sorted((t['ms'], i) for i, t in enumerate(truth) if t['lane'] == lane)
        actual = sorted(a['ms'] for a in alerts if a['lane'] == lane)
        i = j = 0
        while i < len(expected) and j < len(actual):
            delta = actual[j] - expected[i][0]
            if abs(delta) <= tolerance:
                found.add(expected[i][1])
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return found


def evaluate(truth, findings, baseline):
    supported = [f for f in findings if f['status'] == 'supported']
    prior = matches(truth, baseline)
    now = matches(truth, supported)
    return dict(total=len(truth), baseline=len(prior), supported=len(now),
                unmatched=len(supported)-len(now), additional=len(now-prior),
                supported_by_lane=Counter(truth[i]['lane'] for i in now),
                abstained=len(findings)-len(supported))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('truth', 'findings', 'baseline'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(*(json.loads(path.read_text())
                                for path in (args.truth, args.findings, args.baseline))), indent=2))
