"""Offline recovery adapter for a source-aware MIDI draft."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .crash_detection import apply as detect_crashes
from .roll_recovery import recover as recover_rolls
from .tom_spill import apply as screen_toms
from . import groove
from .recovery import refine, timing_review, cymbal_review, tom_review


def read_audio(path):
    rate,x = wavfile.read(path)
    if rate!=48000:
        raise ValueError('Expected 48 kHz audio')
    if x.dtype.kind=='i':
        x = x.astype('f') / float(2**(x.dtype.itemsize*8-1))
    return x


def recover(source, events, dest, *, clean=None, preserved=(), dynamics=True,
            crash_notes=(49,49), backing=None):
    """Write a new take. Keep input drafts and existing takes intact."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    original = read_audio(source)
    preclean = None if clean is None else read_audio(clean)
    rows,log = refine(original,events,dynamics,clean=preclean,preserved=preserved)
    hits = []
    if crash_notes is not None:
        rows,hits = detect_crashes(original,preclean,rows,preserved,crash_notes)
    rows,rolls = recover_rolls(original,rows,preserved)
    bed = None if backing is None else read_audio(backing)
    rows,rolls,report = screen_toms(original,bed,rows,rolls)
    prior = list(rows)
    rows,edits = groove.recover(original,rows,preserved,dynamics=dynamics)
    files = {'pre-groove':prior,'groove':edits,'roll-recovery':rolls,'crash-detection':hits,'events':rows,'decisions':log,'timing-review':timing_review(rows),
             'cymbal-review':cymbal_review(rows),'tom-review':tom_review(original,rows)}
    if backing is not None:
        files["tom-spill"] = report
    payload = {name:json.dumps(data,default=lambda n:n.item(),allow_nan=False)
               for name,data in files.items()}
    dest.mkdir(parents=True,exist_ok=False)
    for name,value in payload.items():
        (dest/(name+'.json')).write_text(value,encoding='utf-8')
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('events',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--clean',type=Path)
    parser.add_argument('--report',type=Path,help='Source-aware report containing preserved pad times')
    parser.add_argument('--no-dynamics',action='store_true')
    parser.add_argument('--no-crash-detection',action='store_true')
    parser.add_argument('--backing',type=Path,help='Aligned non-drum stereo WAV, never the full mix')
    args = parser.parse_args()
    pads = json.loads(args.report.read_text())['pads'] if args.report else ()
    recover(args.source,json.loads(args.events.read_text()),args.dest,clean=args.clean,
            preserved=pads,backing=args.backing,dynamics=not args.no_dynamics,
            crash_notes=None if args.no_crash_detection else (49,49))
