"""Experimental, read-only M35 recognizer for instrument_audit.scan."""
import numpy as np
from scipy.optimize import nnls

from .instrument_audit import features, group, reference_quality
from .voices import TOM


def _bands(post, pre=None):
    for i, x in enumerate(post):
        # A continuing tail should not acquire unit weight just because
        # all the other energy in this band is quiet.
        if pre is not None:
            x = np.maximum(0., x - .85 * np.median(pre[i], axis=0))
        yield x.ravel()


def _normalize(bands):
    norms = np.array([np.linalg.norm(b) for b in bands])
    # Reference the stronger band when the other is mostly leakage.
    # Convert FFT magnitudes to comparable per-window scales.
    strength = norms / [3840., 960.]
    floor = np.maximum(1e-8, .06 * strength.max() * np.array([3840., 960.]))
    return [b / scale for b, scale in zip(bands, np.maximum(norms, floor))]


def prepare(bank, labels):
    """Build per-velocity pitch and treble dictionaries, including masks."""
    quality = reference_quality(bank)
    layers = {}
    for (note, velocity), (_, _, audio) in sorted(bank.items()):
        if note in TOM and quality.get(note, 0.) <= .2:
            continue
        if len(audio) < 7680 or np.std(audio[:7680]) < 1e-7:
            continue
        bands = _normalize(list(_bands(features(audio[:7680]))))
        layer = layers.setdefault(velocity, [[], []])
        for entries, band in zip(layer, bands):
            if np.linalg.norm(band) > .5:
                entries.append((group(note, labels), band))
    models = []
    for layer in layers.values():
        for i, entries in enumerate(layer):
            if entries:
                names, columns = zip(*entries)
                models.append((i, names, np.column_stack(columns)))
    if not models:
        raise ValueError('Need usable reference samples')
    return models


def recognize(models, clip):
    """Score each family in its own band, with shells competing in both."""
    if not models:
        raise ValueError('Need a reference bank')
    if clip.shape != (15360, 2):
        raise ValueError('Need 160 ms before and after the strike')
    pre, post = map(features, np.split(clip, 2))
    if np.max(abs(clip[7680:])) < 1e-6:
        return {}, 0.
    return fit_bands(models, pre, post)


def fit_bands(models, pre, post):
    """Fit selected M35 dictionaries to precomputed feature pairs."""
    targets = _normalize(list(_bands(post, pre)))
    for i, (before, after) in enumerate(zip(pre, post)):
        bg = np.median(np.linalg.norm(before.reshape(len(before), -1), axis=1))
        peak = np.max(np.linalg.norm(after[:2].reshape(2, -1), axis=1))
        ratio = bg / max(peak, 1e-8)
        if i == 1:
            # A bright new attack can be quieter than a decaying crash overall.
            base = np.median(before, axis=0)
            rise = np.max(after[:2], axis=0)
            local = (base + .1 * base.mean()) / np.maximum(rise, 1e-8)
            ratio = min(ratio, np.quantile(local, .15))
        targets[i] *= np.clip(3 * (1 - ratio), 0., 1.)
    results = [[], []]
    for i, names, design in models:
        weights, error = nnls(design, targets[i], maxiter=10 * len(names))
        votes = {}
        for name, value in zip(names, weights):
            if name in ('kick', 'snare') or name.startswith('tom-') == (i == 0):
                votes[name] = votes.get(name, 0.) + float(value)
        results[i].append((votes, error))

    scores = {}
    errors = []
    for layer_results in results:
        if not layer_results:
            continue
        votes, residuals = zip(*layer_results)
        w = np.exp(-5 * np.array(residuals))
        w /= w.sum()
        errors.append(float(w @ residuals))
        for name in sorted(set().union(*votes)):
            score = sum(a * v.get(name, 0.) for a, v in zip(w, votes))
            scores[name] = max(scores.get(name, 0.), float(score))
    return scores, float(np.linalg.norm(errors))
