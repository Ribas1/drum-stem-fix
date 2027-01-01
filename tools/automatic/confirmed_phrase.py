"""Final offline pass for a musician-confirmed cymbal and beat map."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .cymbal_context import SHELL
from .recovery import validate


def fingerprint(source):
    validate(source, [])
    return hashlib.sha256(np.ascontiguousarray(source,dtype='<f4').data).hexdigest()


def remember(path, source, start, end, voice, beats):
    """Persist an explicit correction locally. End is exclusive, times in ms."""
    value = dict(version=1, recording=fingerprint(source), start=start, end=end,
                 voice=voice, beats=[list(r) for r in beats])
    apply(source, [], value)
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2)
    return value


def apply(source, rows, correction, protected=()):
    rows = list(rows)
    validate(source, rows)
    c = correction
    if c['version']!=1 or c['recording']!=fingerprint(source):
        raise ValueError('Different source or unsupported correction')
    a,b,n = c['start'],c['end'],c['voice']
    if (not all(type(v) is int for v in (a,b,n)) or
            not 0<=a<b<=len(source)//48 or n in SHELL or not 0<=n<=127):
        raise ValueError('Invalid phrase or cymbal')
    if any(not 0<=lo<=hi or lo<b and hi>=a for lo,hi in protected):
        raise ValueError('Invalid or overlapping protected range')
    beats = c['beats']
    if not beats or any(not a<=t<b for t,v in beats):
        raise ValueError('Missing or misplaced strike')
    if any(x[0]>=y[0] for x,y in zip(beats,beats[1:])):
        raise ValueError('Beats must increase')
    kept = [[t,k,v] for t,k,v in rows if k in SHELL or not a<=t<b]
    result = sorted(kept+[[t,n,v] for t,v in beats])
    validate(source, result)
    return result


def bounce(source, rows, path, render, protected=()):
    """Render one uninterrupted cymbal bus, never the incoming metal bus."""
    c = json.loads(Path(path).read_text())
    events = apply(source, rows, c, protected)
    a,b = c['start'],c['end']
    strikes = [(t-a,n,v) for t,n,v in events if a<=t<b and n not in SHELL]
    return events, render(strikes, (b-a)*48)


def combine(shell, cymbals):
    if (shell.shape!=cymbals.shape or shell.ndim!=2 or shell.shape[1]!=2
            or not len(shell) or any(x.dtype.kind!='f' for x in (shell,cymbals))):
        raise ValueError('Need aligned stereo float buses')
    result = shell+cymbals
    if not np.isfinite(result).all() or np.max(abs(result))>=1:
        raise ValueError('Invalid or clipped result')
    return result


def switch_warnings(rows, labels):
    """Report a voice change across a continuing pulse, never rewrite by guess.

    Three preceding strikes and two following strikes must be isolated
    within the cymbal track. Shell arrangement is deliberately irrelevant.
    """
    import statistics
    hits = sorted((t,n) for t,n,_ in rows if n not in SHELL)
    warnings = []
    for i in range(3,len(hits)-1):
        times,notes = zip(*hits[i-3:i+2])
        families = [labels.get(n) for n in notes]
        if (len(set(notes[:3]))==1 and notes[3]==notes[4] and notes[2]!=notes[3]
                and len(set(families))==1 and families[0] is not None):
            families = [f'{labels[n]} ({n})' for n in notes]
        if (None in families or len(set(families[:3]))!=1 or
                families[3]!=families[4] or families[2]==families[3]):
            continue
        gaps = np.diff(times)
        step = statistics.median(map(int,gaps))
        if 100<=step<=1500 and all(abs(v-step)<=max(12,.08*step) for v in gaps):
            warnings.append((times[3],families[2],families[3]))
    return warnings


def resolve(source, rows, directory, labels, protected=()):
    """Final post-mapping hook. Load matching feedback before host rendering."""
    rows = [list(r) for r in rows]
    key = fingerprint(source)
    validate(source,rows)
    locks = list(protected)
    matched = []
    for path in sorted(Path(directory).glob('*.json')):
        c = json.loads(path.read_text())
        if c.get('recording')!=key:
            continue
        if any(c['start']<=t<c['end'] and n not in SHELL and n not in labels
               for t,n,_ in rows):
            raise ValueError('Unmapped instrument in confirmed phrase')
        if c['voice'] not in labels:
            raise ValueError('Missing confirmed voice in active map')
        rows = apply(source,rows,c,locks)
        locks.append((c['start'],c['end']-1))
        matched.append(path.name)
    return rows, matched, switch_warnings(rows,labels)
