"""Offline opt-in branch after match_phrase_voices. No baseline input."""
from pathlib import Path
from scipy.io import wavfile
from . import guarded_mix, verification, performance_trial, attack_review
from .pipeline import save
from .cymbal_context import SHELL


def run(dest,source,base,fixed,rows,pads=(),*,checks=(),bank=None,bounce=None,scale=1.):
    """Write a candidate and its gate. Experimental shell renders are review only."""
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    y,blocks,evidence,counts=guarded_mix.refine(source,base,fixed,rows,pads)
    report=verification.compare(source,base,y,rows,checks)
    accepted=not any(r['worse'] for r in report)
    save(dest/'analysis.json',dict(blocks=blocks,evidence=evidence,support=counts,
                                     independent=attack_review.inspect(source,rows)))
    save(dest/'checks.json',dict(accepted=accepted,results=report))
    save(dest/'events.json',rows)
    matched=y if accepted else base
    wavfile.write(dest/'Matched.wav',48000,matched.astype('f'))
    if bank is not None:
        alt,changes,groups,added=performance_trial.candidates(source,rows,bank,pads)
        trial=dict(events=alt,changes=changes,groups=groups,added=added)
        if bounce is not None and (changes or added):
            control,proposed=[bounce([r for r in events if r[1] in SHELL]) for events in [rows,alt]]
            test=verification.review_shells(source,matched,control,proposed,rows,changes+added,scale)
            if abs(test).max()>=1:
                trial['rejected']='clip'
            else:
                trial['checks']=verification.compare(source,matched,test,rows,checks)
                trial['rejected']=any(r['worse'] for r in trial['checks'])
        save(dest/'experimental.json',trial)
    return matched,accepted
