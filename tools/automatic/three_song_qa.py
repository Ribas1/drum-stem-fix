"""Private full-bounce QA. Run with python -m tools.automatic.three_song_qa manifest.json."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

from . import calibration, phrase_guard
from .cymbal_continuity import regression
from .recovery import validate


def audio(path):
    rate, x = wavfile.read(path)
    if rate != 48000 or x.ndim != 2 or x.shape[1] != 2:
        raise ValueError('Expected stereo 48 kHz WAV')
    if x.dtype.kind == 'i':
        x = x.astype('f') / float(2**(8*x.dtype.itemsize-1))
    validate(x, [])
    if not np.any(x):
        raise ValueError('Silent recording')
    return x


def check(source, base, trial, rows, draft, cases, labels, model=None):
    if source.shape != base.shape or source.shape != trial.shape:
        raise ValueError('Full-length audio must align exactly')
    validate(source, rows)
    validate(base, rows)
    validate(trial, draft)
    if not rows or not draft:
        raise ValueError('Missing performance')
    if not cases or len({c['name'] for c in cases}) != len(cases):
        raise ValueError('Provide uniquely named listening intervals')
    for case in cases:
        if (not case['name'] or not all(type(case[k]) is int for k in ('start', 'end'))
                or not np.isfinite(case.get('tolerance', .25))
                or case.get('tolerance', .25) < 0 or type(case.get('lock', True)) is not bool):
            raise ValueError('Invalid review case')
    checks = regression(source, base, trial, cases)
    protected = []
    before, after = set(map(tuple, rows)), set(map(tuple, draft))
    changed = before ^ after
    for case, result in zip(cases, checks):
        a, b = case['start'], case['end']
        result['events_same'] = not any(a <= t < b for t, _, _ in changed)
        if case.get('lock', True):
            protected.append((a, b-1))
            result['passed'] &= result['unchanged'] and result['events_same']
    peak = float(np.max(abs(trial)))
    # Look for newly silent blocks, including the final partial block.
    drops = [i//48 for i in range(0, len(base), 4800)
             if np.max(abs(base[i:i+4800])) > 1e-4 and np.max(abs(trial[i:i+4800])) < 1e-7]
    shell_changes = sorted(r for r in changed if r[1] in (35, 36, 37, 38, 40))
    report = dict(frames=len(base), peak=peak, clipped_samples=int(np.sum(abs(trial) >= 1)),
                  dropout_ms=drops, removed=sorted(before-after), added=sorted(after-before),
                  kick_snare_changes=shell_changes, cases=checks,
                  identical_audio=np.array_equal(base, trial),
                  phrase_suggestions=phrase_guard.suggest(source, draft, labels, protected),
                  passed=peak < 1 and not drops and not shell_changes and
                  all(r['passed'] for r in checks))
    if model is not None:
        hits, skipped = calibration.review(source, draft, labels, model, protected=protected)
        report.update(proposals=hits, counts=Counter(k for _, k, _ in hits), skipped_ms=skipped)
    return report


def run(manifest):
    manifest = Path(manifest)
    root = manifest.parent
    config = json.loads(manifest.read_text())
    songs = config['songs']
    if len(songs) != 3 or {s['id'] for s in songs} != {1, 2, 3}:
        raise ValueError('Expected exactly songs 1, 2 and 3')
    for field in ('baseline', 'trial'):
        if len({(root/s[field]).resolve() for s in songs}) != 3:
            raise ValueError('Repeated full bounce path')
    results, seen = {}, set()
    for song in songs:
        labels = {int(k): v for k, v in song['labels'].items()}
        source = audio(root/song['source'])
        fingerprint = hashlib.sha256(source.astype('<f4', copy=False).tobytes()).digest()
        if fingerprint in seen:
            raise ValueError('Duplicate source')
        seen.add(fingerprint)
        bank = {}
        for note, velocity, filename in song.get('bank', []):
            if (note, velocity) in bank:
                raise ValueError('Duplicate reference layer')
            bank[note, velocity] = None, None, audio(root/filename)
        model = calibration.prepare(bank, labels) if bank else None
        rows, draft = [json.loads((root/song[k]).read_text()) for k in ('baseline_events', 'events')]
        results[song['id']] = check(source, audio(root/song['baseline']), audio(root/song['trial']),
                                    rows, draft, song['cases'], labels, model)
    return results


if __name__ == '__main__':
    reports = run(sys.argv[1])
    print(json.dumps(reports, allow_nan=False, indent=2))
    sys.exit(0 if all(r['passed'] for r in reports.values()) else 1)
