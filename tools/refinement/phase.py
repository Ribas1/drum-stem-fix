"""Review early kick placements against a locally stable subdivision."""
import numpy as np


def suggestions(source, clean, anchors, kicks, subdivision_ms):
    """Inputs are millisecond band envelopes and millisecond onsets.

    Use nearby non-kick anchors spanning the region and previously screened
    kick times. Returns suggestions, without mutating the performance.
    """
    if source.shape != clean.shape or source.ndim != 2 or source.shape[1] < 8:
        raise ValueError('Aligned band envelopes required')
    if not 120 <= subdivision_ms <= 400:
        raise ValueError('Expected subdivision between 120 and 400 ms')
    times = np.unique(anchors)
    if len(times) < 4:
        return []
    steps = np.rint((times-times[0])/subdivision_ms)
    if len(np.unique(steps)) < 4:
        return []
    period, origin = np.polyfit(steps, times, 1)
    if abs(period/subdivision_ms-1) > .04 or max(abs(times-origin-period*steps)) > 12:
        return []

    def peak(a, target):
        rise = a[target-12:target+13,3:8] - a[target-18:target+7,3:8]
        flux = rise.clip(0).mean(axis=1)
        if flux.max() < 4:
            return None
        return target-12+int(flux.argmax())

    result = []
    for t in sorted(set(kicks)):
        g = round(float(origin+period*round((t-origin)/period)))
        if not (times[0] <= t < g <= times[-1] and 30 < g-t < 60):
            continue
        if g < 18 or g+13 > len(source):
            continue
        if any(u != t and abs(u-g) < 75 for u in kicks):
            continue
        a,b = peak(source,g),peak(clean,g)
        if a is None or b is None or abs(a-b) > 6:
            continue
        # Compensate for the six-millisecond flux interval.
        result.append(dict(ms=int(t), proposed_ms=round((a+b)/2)-3))
    return result
