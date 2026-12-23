"""Small deterministic controls for offline evaluation. No model or audio assets."""
from math import isfinite, log10
from statistics import median


def matches(predicted, reference, tolerance):
    """Match sorted integer frame positions for one instrument, earliest first."""
    if not isinstance(tolerance, int) or tolerance < 0:
        raise ValueError("invalid tolerance")
    predicted, reference = tuple(predicted), tuple(reference)
    for seq in (predicted, reference):
        if any(not isinstance(x, int) or x < 0 for x in seq) or any(a > b for a, b in zip(seq, seq[1:])):
            raise ValueError("expected ordered frame positions")
    i = j = 0
    errors = []
    while i < len(predicted) and j < len(reference):
        delta = predicted[i] - reference[j]
        if abs(delta) <= tolerance:
            errors.append(delta)
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return errors, len(predicted) - len(errors), len(reference) - len(errors)


def correction(reference, observed, limit=3.0):
    """Median dB offset of paired positive attack RMS values. No rendering."""
    if len(reference) != len(observed) or not isfinite(limit) or limit < 0:
        raise ValueError("invalid pairing or correction bound")
    differences = []
    for a, b in zip(reference, observed):
        if not (isfinite(a) and isfinite(b) and a >= 0 and b >= 0):
            raise ValueError("invalid RMS")
        if a and b:
            differences.append(20 * (log10(a) - log10(b)))
    if len(differences) < 4:
        return None
    return max(-limit, min(limit, median(differences)))
