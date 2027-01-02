"""Read-only, paired retrospective measurements. No decisions or audio edits."""
import hashlib
from pathlib import Path
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root, expected):
    if not expected:
        raise ValueError("No reference evidence")
    for name, value in expected.items():
        if digest(Path(root) / name) != value:
            raise ValueError(f"Evidence changed: {name}")


def layer_trace(events, anchors, voices, tolerance=45):
    """Report simultaneous layers without counting the same event twice."""
    if tolerance < 0 or any(b - a <= 2*tolerance for a,b in zip(anchors, anchors[1:])):
        raise ValueError("Overlapping or reversed probes")
    return [sorted(n for t,n,v in events if n in voices and abs(t-a) <= tolerance)
            for a in anchors]


def paired(source, before, after):
    """Compare errors per feature. Negative deltas mean lower error only."""
    if not source or source.keys() != before.keys() or source.keys() != after.keys():
        raise ValueError("Different features")
    result = {}
    for key in source:
        x,a,b = [np.asarray(d[key], dtype=float) for d in (source,before,after)]
        if x.shape != a.shape or a.shape != b.shape or not x.size:
            raise ValueError("Unaligned measurements")
        change = np.abs(b-x) - np.abs(a-x)
        if not np.isfinite(change).all():
            raise ValueError("Invalid measurement")
        result[key] = float(change.mean())
    return result
