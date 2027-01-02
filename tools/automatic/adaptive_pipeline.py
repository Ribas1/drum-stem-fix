"""Opt-in integration following the accepted guarded pass."""
import argparse,json
from pathlib import Path
from scipy.io import wavfile
from . import adaptive_mix,metal_observer,prepare_take,iteration_review
from .pipeline import save,read_audio


def run(dest,source,base,fixed,rows,pads=(),checks=(),*,kit=None,labels=None,native=False,references=None):
    """Run on aligned 48 kHz stereo. Proposals cannot mutate the accepted event map."""
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    y,report=adaptive_mix.run(source,base,fixed,rows,pads,checks)
    refs=dict(references or {})
    refs.setdefault('previous',(base,rows,'Input mix and its supplied event map'))
    audit=iteration_review.review(source,y,rows,labels or {},refs)
    report['review_status']=audit['status']
    report['ready_for_listening']=report['passed'] and audit['status']=='clear'
    save(dest/'musical-review.json',audit)
    save(dest/'validation.json',report)
    save(dest/'events.json',rows)
    if kit is not None:
        if not labels:raise ValueError('Pass the calibrated kit family labels')
        _,proposals=metal_observer.propose(source,rows,metal_observer.calibrate(kit),labels,pads)
        save(dest/'review-only.json',proposals)
    wavfile.write(dest/'Adaptive.wav',48000,y.astype('f'))
    if native:
        prepare_take.write(dest/'Matched.sfr',source,y)
    return report


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ('dest','source','base','fixed','events'):
        arg.add_argument(key,type=Path)
    arg.add_argument('--pads',type=Path)
    arg.add_argument('--checks',type=Path)
    arg.add_argument('--native',action='store_true')
    arg.add_argument('--references',type=Path,help='Private review manifest relative to its directory')
    a=arg.parse_args()
    def data(path):
        return json.loads(path.read_text()) if path else []
    references={}
    if a.references:
        for name,entry in data(a.references).items():
            folder=a.references.parent
            references[name]=(read_audio(folder/entry['audio']),data(folder/entry['events']),entry['provenance'])
    result=run(a.dest,read_audio(a.source),read_audio(a.base),read_audio(a.fixed),
               data(a.events),data(a.pads),data(a.checks),native=a.native,references=references)
    if not result['passed']:
        raise SystemExit('Metric regression. Retained previous audio.')
    if not result['ready_for_listening']:
        raise SystemExit('Musical review '+result['review_status']+'. Inspect musical-review.json.')
    print('Automated checks clear. Listening approval pending.')
