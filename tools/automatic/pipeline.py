"""Offline driver. Front end and kit renderer are supplied by the host."""
import json
from pathlib import Path
import numpy as np
from .evidence import measure
from .performance import refine


def save(path, data):
    path.write_text(json.dumps(data,default=lambda a:a.item(),allow_nan=False))


def run(source, dest, transcribe, stereo_draft, bounce, finish):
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
    save(dest/'events.json',events)
    bounce(dest,events)
    return events
