"""Non-destructive checks on a selected window of refinement.review envelopes."""
import numpy as np
from scipy.signal import find_peaks


def transients(a):
    # A pitch envelope can crest between two distinct stick attacks.
    flux = np.maximum(0, a[6:,3:8] - a[:-6,3:8]).mean(axis=1)
    return find_peaks(flux, distance=35, height=5, prominence=4)[0]+6


def inspect(source, cleaned, rows, begin, end):
    """Report times in ms. A flag is not an instruction to add or delete a note."""
    if source.shape != cleaned.shape or source.ndim != 2 or source.shape[1] < 8:
        raise ValueError('Aligned band envelopes required')
    if not 0 <= begin < end <= len(source):
        raise ValueError('Invalid review window')
    peaks = transients(source)
    other = transients(cleaned)
    notes = sorted((t,n) for t,n,v in rows if v)
    result = []
    for t,n in notes:
        if n not in (41,43,45,47,48,50) or not begin <= t < end:
            continue
        if np.any(abs(peaks-t) < 16) or np.any(abs(other-t) < 16):
            continue
        nearby = [int(u) for u in peaks if begin <= u < end and 16 <= abs(u-t) <= 85
                  and np.any(abs(other-u) <= 7)
                  and not any(abs(v-u) < 15 for v,_ in notes)]
        left = [u for u in nearby if u < t]
        right = [u for u in nearby if u > t]
        if left and right and 52 <= right[0]-left[-1] <= 115:
            result.append(dict(ms=t, kind='possible split tom', attacks=[left[-1],right[0]]))
    kicks = [t for t,n in notes if begin <= t < end and n in (35,36)]
    pairs = [(a,b) for a,b in zip(kicks,kicks[1:]) if 32 <= b-a <= 58]
    # Require multiple separate occurrences, so one fast roll cannot qualify.
    for a,b in pairs:
        peers = [u for u,v in pairs if abs(v-u-(b-a)) <= 5]
        if (any(u <= a-150 for u in peers) or any(u >= a+150 for u in peers)):
            result.append(dict(ms=a, kind='short kick pair', interval=b-a))
    return sorted(result, key=lambda x:x['ms'])
