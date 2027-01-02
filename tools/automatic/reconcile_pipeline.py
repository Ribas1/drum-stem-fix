"""Offline pass following adaptive_pipeline. Evaluation data stays outside render."""
from pathlib import Path
from scipy.io import wavfile
from . import cymbal_reconcile, iteration_review, verification, prepare_take
from .pipeline import save


def run(dest, source, base, rows, draft, kit, labels, *, approved, pads=(),
        checks=(), native=False):
    """Pass the approved (audio, proxy events, provenance) solely for review."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    y, events, edits = cymbal_reconcile.render(source, base, rows, draft, kit, labels, pads)
    refs = dict(approved=approved, previous=(base, rows, 'Incoming adaptive audio and events'))
    review = iteration_review.review(source, y, events, labels, refs)
    scores = verification.compare(source, base, y, rows, checks)
    passed = not any(item['worse'] for item in scores)
    report = dict(passed=passed, review_status=review['status'], checks=scores,
                  ready_for_listening=passed and review['status']=='clear')
    save(dest/'events.json', events)
    save(dest/'edits.json', edits)
    save(dest/'musical-review.json', review)
    save(dest/'validation.json', report)
    wavfile.write(dest/'Reconciled.wav', 48000, y.astype('f'))
    if native and passed:
        prepare_take.write(dest/'Trial.sfr', source, y)
    return report
