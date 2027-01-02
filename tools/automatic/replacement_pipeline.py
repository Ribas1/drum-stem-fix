"""Opt-in offline post-pass on aligned M84 output."""
from pathlib import Path
from scipy.io import wavfile
from . import full_cymbal,iteration_review,verification,recording_audit,prepare_take
from .pipeline import save
from .recovery import validate


def run(dest,source,parent,old,rows,draft,labels,bounce,*,capture=None,approved=None,pads=(),checks=(),native=False):
    """Use references and regression cases only for review after rendering."""
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    validate(source,draft)
    events=rows
    y,log=full_cymbal.render(source,parent,old,rows,labels,bounce,pads,capture=capture)
    refs={'previous':(parent,rows,'Input M84 performance')}
    if approved is not None:
        refs['approved']=approved
    review=iteration_review.review(source,y,events,labels,refs)
    report=recording_audit.inspect(source,y,events,review['source_probes_ms'])
    recording_audit.investigate(report,events,draft)
    passed=True
    for name,(ref,_,_) in refs.items():
        scores=verification.compare(source,ref,y,rows,checks)
        save(dest/(name+'.json'),scores)
        passed=passed and not any(s['worse'] for s in scores)
    decision=dict(passed=passed,status=review['status'],
                  ready_for_listening=bool(passed and review['status']=='clear' and not report['regions']))
    for name,data in [('events',events),('log',log),('scan',report),('review',review),('validation',decision)]:
        save(dest/(name+'.json'),data)
    wavfile.write(dest/'Candidate.wav',48000,y.astype('f'))
    if native and passed:
        prepare_take.write(dest/'Trial.sfr',source,y)
    return decision
