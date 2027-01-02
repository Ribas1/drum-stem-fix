"""Conservative tom veto for aligned drum and independent non-drum buses."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .leakage import features, cosine, level
from .recovery import TOMS, validate


def filter_toms(drums, backing, events):
    rows = list(events)
    validate(drums, rows)
    if backing.shape != drums.shape or backing.dtype.kind != 'f' or not np.isfinite(backing).all():
        raise ValueError('Provide aligned stereo floating point accompaniment')
    keep, log = [], []
    body = butter(2, (80,350), fs=48000, btype="bandpass", output="sos")
    for row in rows:
        t, n, _ = row
        if n not in TOMS or t < 10 or (t+125)*48 > len(drums):
            keep.append(row)
            continue
        sl = slice((t-10)*48, (t+125)*48)
        x, y = drums[sl], backing[sl]
        f = features(x, y)
        side = level((x[:,0]-x[:,1])/2) - level(x.mean(1))
        attack = cosine(x[480:1920], y[480:1920])
        tail = cosine(x[1920:6000], y[1920:6000])
        # A genuine drum can coincide with a guitar. Remove the shared
        # component for analysis only and protect independent drum energy.
        scale = np.sum(x*y)/max(1e-12,np.sum(y*y))
        residual = sosfiltfilt(body, x-scale*y, axis=0)
        body_db = level(residual[480:2160]) - level(x)
        center_db = level(residual[480:2160].mean(1)) - level(x)
        shared = (min(level(x), level(y)) > -60 and side > 0 and
                f['wave'] > .65 and f['spectrum'] > .75 and
                attack > .55 and tail > .65)
        # Only near-copies with negligible independent energy qualify.
        residual_db = level(x-scale*y) - level(x)
        veto = shared and body_db < -15 and residual_db < -18
        action = 'omit' if veto else 'review' if shared else 'keep'
        if not veto:
            keep.append(row)
        log.append(dict(ms=int(t), note=int(n), attack=attack, tail=tail,
                        side_db=side, body_db=body_db, center_db=center_db,
                        residual_db=residual_db, shared=bool(shared),
                        action=action, veto=bool(veto), **f))
    return keep, log


def apply(drums, backing, rows, rolls):
    if backing is None:
        return rows, rolls, []
    kept, log = filter_toms(drums, backing, rows)
    retained = {(t,n) for t,n,_ in kept}
    return kept, [h for h in rolls if (h['ms'],h['note']) in retained], log
