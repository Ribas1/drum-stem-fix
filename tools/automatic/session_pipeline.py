"""One offline finishing path for adaptive renders or already reconciled takes."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from . import cymbal_reconcile, cymbal_finish, recording_audit
from . import verification, iteration_review, prepare_take
from .pipeline import save
from .recovery import validate


def run(dest,source,base,rows,draft,kit,labels,*,pads=(),checks=(),approved=None,
        reconciled=False,native=False):
    """Inputs at 48 kHz. References and listening cases never enter inference."""
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    validate(source,draft)
    if reconciled:
        control,events,decisions=base,rows,[]
    else:
        control,events,decisions=cymbal_reconcile.render(source,base,rows,draft,kit,labels,pads)
    trial,changes=cymbal_finish.refine(source,control,events,kit,labels,pads)
    refs={'previous':(control,events,'Reconciled parent')}
    if approved is not None:
        refs['approved']=approved
    # Reuse an identical parent review rather than recomputing spectra.
    same=(approved is not None and approved[2] and
          np.array_equal(approved[0],control) and np.array_equal(approved[1],events))
    if same:
        refs.pop('approved')
    review=iteration_review.review(source,trial,events,labels,refs)
    if same:
        previous=review['comparisons']['previous']
        review['comparisons']['approved']=dict(previous,provenance=approved[2])
        review['status']='review' if (previous['events'] or previous['weaker_windows']
                                      or review['source_probes_ms']) else 'clear'
    scan=recording_audit.inspect(source,trial,events,review['source_probes_ms'])
    recording_audit.investigate(scan,events,draft)
    scores=verification.compare(source,control,trial,events,checks)
    passed=not any(s['worse'] for s in scores)
    if approved is not None and not same:
        other=verification.compare(source,approved[0],trial,events,checks)
        save(dest/'approved-checks.json',other)
        passed=passed and not any(s['worse'] for s in other)
    report=dict(passed=passed,checks=scores,status=review['status'],
                unresolved=len(scan['regions'])+len(scan['attacks']),
                ready_for_listening=bool(passed and review['status']=='clear' and not scan['regions']))
    for name,value in [('events',events),('reconciliation',decisions),('edits',changes),
                       ('musical-review',review),('recording-audit',scan),('validation',report)]:
        save(dest/(name+'.json'),value)
    wavfile.write(dest/'Candidate.wav',48000,trial.astype('f'))
    if passed and native:
        prepare_take.write(dest/'Trial.sfr',source,trial)
    return report
