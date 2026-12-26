"""One analysis pass from source, preclean, draft notes and a draft kit render."""
import numpy as np
from grooves.context import audit, bands, midi_events
from refinement.review import envelope, review
from refinement.loops import inspect
from cymbals import review as cym
from toms import tom


def measure(source, clean, render, midi):
    paths = (source,clean,render)
    rows = tom.read_notes(midi)
    curves = [envelope(path) for path in paths]
    a,b,c = curves
    if not a.shape == b.shape == c.shape:
        raise ValueError('The draft bounce must match the source length')
    repeats = audit(*(bands(p) for p in paths), midi_events(midi))
    data = dict(rows=rows, repeats=repeats, review=review(a,b,c,rows,repeats),
                loops=inspect(a,b,rows,0,len(a)),
                metal=cym.review(*(cym.envelopes(p) for p in paths),cym.read_notes(midi)),
                toms=tom.audit(source,rows,clean)['candidates'])
    return np.stack(curves),data
