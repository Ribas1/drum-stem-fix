"""M40 offline reranking of existing M39 hypotheses. No event insertion."""
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import strikes, tom_guard


def band(name):
    if name in ('tom-41', 'tom-43'):
        return 'low'
    return 'tom' if name.startswith('tom-') else 'metal'


def features(hits, high, low):
    for t, key, value in hits:
        metal = band(key) == 'metal'
        levels = high if metal else low
        i = int(round(t / 8)) + 12
        before = np.mean(levels[i-3:i-1])
        peak = max(levels[i:i+4])
        rise = (peak-before) / max(peak+before, 1e-10)
        share = peak / max(max(levels), 1e-10)
        others = [(u, k, v) for u, k, v in hits
                  if (band(k) == 'metal') == metal and (u, k) != (t, key)]
        near = max((v for u, k, v in others if abs(t-u) <= 16), default=0.)
        repeat = max((v for u, k, v in others if k == key and u < t-16), default=0.)
        earlier = max((v for u, k, v in others if u < t-16), default=0.)
        yield np.array([1., value, np.sqrt(value), near, repeat, earlier,
                        rise, share, rise*repeat, share*earlier, near*value])


def learn(rows):
    """Fit regularized logistic models from labeled, independent windows."""
    examples = {name: [] for name in ('low', 'tom', 'metal')}
    for _, _, truth, hits, high, low in rows:
        claimed = set()
        for (t, key, _), x in sorted(zip(hits, features(hits, high, low)),
                                     key=lambda pair: -pair[0][2]):
            choices = [(abs(t-u), i) for i, (u, k) in enumerate(truth)
                       if k == key and abs(t-u) <= 12 and i not in claimed]
            if choices:
                claimed.add(min(choices)[1])
            examples[band(key)].append((x, int(bool(choices))))
    weights = {}
    for name, pairs in examples.items():
        x, y = map(np.array, zip(*pairs))

        def objective(w):
            z = x @ w
            loss = np.sum(np.logaddexp(0., z) - y*z) + .25*(w @ w)
            return loss, x.T @ (expit(z)-y) + .5*w

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
        if not result.success:
            raise RuntimeError(result.message)
        weights[name] = result.x.round(7).tolist()
    return weights


def rank(weights, hits, high, low):
    result = []
    for (t, key, value), x in zip(hits, features(hits, high, low)):
        # Align the existing .30 review threshold with conservative odds.
        # A nearby strong cymbal can mask the onset of a quieter layer.
        cutoff = .80
        if band(key) == 'metal':
            cutoff = .65 if x[3] > .35 or x[4] > .35 else .75
        score = expit(x @ weights[band(key)] + logit(.30) - logit(cutoff))
        result.append((t, key, float(score)))
    return result


def observe(kit, clip):
    hits = tom_guard.detect(kit, clip)
    low, high = strikes._features(clip)
    return hits, np.linalg.norm(high, axis=1), np.linalg.norm(low, axis=1)


def prepare(bank, labels):
    weights = json.loads(Path(__file__).with_name('m40.json').read_text())
    return tom_guard.prepare(bank, labels), weights


def detect(model, clip):
    kit, weights = model
    return rank(weights, *observe(kit, clip))


def review(source, rows, labels, model, *, extra=(), protected=(), threshold=.30):
    """Check edge proposals again with the candidate inside the fitting grid."""
    rows, extra = list(rows), list(extra)
    hits, skipped = strikes.review(source, rows, labels, model, extra=extra,
                                   protected=protected, threshold=threshold, detector=detect)
    anchors = sorted(({t for t, _, _ in rows} | set(extra)) - set(skipped))
    kept = []
    for t, key, value in hits:
        # Fits can pile up at the last available offset when a later
        # strike bleeds into the window. Require an interior observation.
        i = bisect_left(anchors, t-74)
        if i == len(anchors) or anchors[i] > t+4:
            center = t-32
            if center < 160 or (center+160)*48 > len(source):
                continue
            other = detect(model, source[(center-160)*48:(center+160)*48])
            if not any(k == key and abs(offset-32) <= 12 and score > threshold
                       for offset, k, score in other):
                continue
        kept.append((t, key, value))
    return kept, skipped
