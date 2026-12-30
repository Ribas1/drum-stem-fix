"""Offline driver. Front end and kit renderer are supplied by the host."""
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .cymbal_balance import balance
from .evidence import measure
from .dynamics import match
from .transcription_audit import audit, features, shortlist
from .performance import refine
from .recover_performance import read_audio
from .crash_detection import apply as detect_crashes


def save(path, data):
    path.write_text(json.dumps(data,default=lambda a:a.item(),allow_nan=False))


def run(source, dest, transcribe, stereo_draft, bounce, finish, *, crash_notes=(49,49),
        preserved=(), articulation_model=None, reviewed=()):
    """Run in a new directory. No prior song drafts or target files as inputs."""
    source,dest = Path(source),Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    transcribe(source,dest/'draft')
    stereo_draft(dest)
    curves,data = measure(dest/'draft/Original-Drums.wav',dest/'draft/Preclean-Drums.wav',
                          dest/'initial.wav',dest/'initial.mid')
    save(dest/'evidence.json',data)
    rows,log = refine(curves,data)
    save(dest/'decisions.json',log)
    save(dest/'performance.json',rows)
    if not rows:
        raise ValueError('No detected performance')
    events = finish(dest,rows,curves,data)
    hits = []
    if crash_notes is not None:
        events,hits = detect_crashes(
            read_audio(dest/'draft/Original-Drums.wav'),
            read_audio(dest/'draft/Preclean-Drums.wav'),
            events,preserved,crash_notes)
        save(dest/'crash-detection.json',hits)
    original = read_audio(dest/'draft/Original-Drums.wav')
    raw = features(original)
    clean_path = dest/'draft/Preclean-Drums.wav'
    clean = features(read_audio(clean_path)) if clean_path.exists() else raw
    save(dest/'audit.json',audit(raw,clean,events,articulation_model,preserved))
    save(dest/'listen.json',shortlist(raw,clean,hits,articulation_model,reviewed))
    save(dest/'events.json',events)
    buses = bounce(dest,events)
    if isinstance(buses,dict) and 'cymbal_buses' in buses:
        kit = buses['cymbal_buses']
        matched,changes = balance(
            original,kit['mix'],kit['hats'],
            events,kit['crashes'],preserved)
        save(dest/'cymbal-balance.json',changes)
        if 'instrument_buses' in kit:
            matched,edits = match(original,matched,events,kit['instrument_buses'],preserved)
            save(dest/'dynamics.json',edits)
        # Float output leaves headroom management to the host.
        wavfile.write(dest/'Balanced-Drums.wav',48000,matched.astype('f'))
    return events
