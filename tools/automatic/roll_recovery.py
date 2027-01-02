"""Find unrepresented drum attacks inside short runs of mapped toms."""
import numpy as np
from scipy.signal import find_peaks
from .performance_match import envelopes
from .recovery import TOMS, validate


def recover(source, events, preserved=(), protected=()):
    """Insert only measured, unassigned strikes. Times are integer ms."""
    rows = list(events)
    row_type = tuple if rows and isinstance(rows[0],tuple) else list
    validate(source, rows)
    locks = list(protected) + [(t-55, t+55) for t in preserved]
    if any(a>b for a,b in locks):
        raise ValueError('Reversed protected interval')
    anchors = sorted(tuple(r) for r in rows if r[1] in TOMS)
    occupied = {t for t,_,_ in rows}
    found = []
    for (a,na,va),(b,nb,vb) in zip(anchors, anchors[1:]):
        if not 75 <= b-a <= 480 or a<50 or (b+70)*48>len(source):
            continue
        if any(lo<=b and hi>=a for lo,hi in locks):
            continue
        # The body, stick attack and treble must rise together. An existing
        # cymbal may establish spacing but never licenses an extra layer.
        env = envelopes(source[(a-50)*48:(b+70)*48])
        _,body,stick,air = env
        peaks = find_peaks(stick+air, prominence=6, distance=14)[0]
        times = a-50+peaks*2
        ends = []
        for t in (a,b):
            near = [p for p,u in zip(peaks,times) if abs(t-u)<=16]
            if not near:
                break
            ends.append(max(near,key=lambda p:stick[p]+air[p]))
        if len(ends)!=2:
            continue
        left,right = ends
        middle = []
        for p in peaks:
            if not left+16 <= p <= right-16:
                continue
            rise = env[:,p-2:p+4].max(1)-env[:,p-12:p-4].min(1)
            if (rise[1]<5 or rise[2]<5 or rise[3]<5 or
                    body[p]<min(body[left],body[right])-15 or
                    stick[p]<min(stick[left],stick[right])-15 or
                    air[p]<min(air[left],air[right])-16):
                continue
            middle.append(p)
        if not middle:
            continue
        # Test spacing after detection. Do not populate gaps in a grid.
        gaps = np.diff([left,*middle,right])*2
        step = np.median(gaps)
        if step>150 or max(abs(gaps-step))>max(9,.18*step):
            continue
        lag = round(((left*2-50)+(right*2-50-(b-a)))/2)
        for p in middle:
            t = int(a-50+2*p-lag)
            if any(abs(u-t)<=22 for u in occupied):
                continue
            # Infer articulation from local body and attack, not a saved take.
            def distance(j):
                return abs((body[p]-stick[p])-(body[j]-stick[j]))
            note = na if distance(left)<distance(right) else nb
            delta = stick[p]-(stick[left]+stick[right])/2
            velocity = int(np.clip(round((va+vb)/2+2*delta),1,127))
            rows.append(row_type((t,note,velocity)))
            occupied.add(t)
            found.append(dict(ms=t,note=int(note),velocity=velocity,
                              anchors=[int(a),int(b)],spacing_ms=float(step)))
    validate(source,rows)
    return (sorted(rows,key=tuple) if found else rows),found
