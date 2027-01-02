"""Read-only comparison against previous and approved takes, independent of fit scores."""
from collections import Counter, defaultdict
import numpy as np
from scipy.signal import find_peaks
from .cymbal_context import SHELL
from .cymbal_decay import profile
from .recovery import validate


def lane(n):
    if n not in SHELL:
        return 'metal'
    return 'kick' if n in (35,36) else 'snare' if n in (37,38,40) else 'tom'


def event_diff(reference,candidate,labels,tolerance=45):
    # Maximum one match per event. Preserve multiple simultaneous voices.
    from scipy.optimize import linear_sum_assignment
    changes=[]
    for group in ('metal','kick','snare','tom'):
        orig,new=[sorted([list(r) for r in rows if lane(r[1])==group])
                  for rows in (reference,candidate)]
        a,b=[np.array(rows,dtype=int).reshape(-1,3) for rows in (orig,new)]
        lag=abs(a[:,None,0]-b[None,:,0])
        cost=lag+8*(a[:,None,1]!=b[None,:,1])
        i,j=linear_sum_assignment(np.where(lag<=tolerance,cost,1e9))
        pairs=[(u,v) for u,v in zip(i,j) if lag[u,v]<=tolerance]
        left={u for u,v in pairs}
        right={v for u,v in pairs}
        def log(kind,x,y):
            changes.append(dict(kind=kind,lane=group,ms=(x or y)[0],before=x,after=y))
        for u,v in pairs:
            x,y=orig[u],new[v]
            if x[1]!=y[1]:log('voice',x,y)
            if abs(x[0]-y[0])>=15:log('timing',x,y)
            if abs(x[2]-y[2])>=15:log('accent',x,y)
        for u,x in enumerate(orig):
            if u not in left:log('missing',x,None)
        for v,y in enumerate(new):
            if v not in right:log('extra',None,y)
    # Follow the same reference voice through interleaved hits. Matching
    # individual notes alone can hide a new layer halfway through a phrase.
    voices=defaultdict(list)
    metal=[(t,n) for t,n,v in candidate if n not in SHELL]
    for t,n,v in sorted(reference):
        if n not in SHELL:voices[n].append(t)
    def name(n):return labels.get(n,labels.get(str(n),str(n)))
    for n,times in voices.items():
        for j in range(len(times)-3):
            run=times[j:j+4]
            steps=np.diff(run)
            if min(steps)<100 or max(steps)>1500 or max(steps)>1.18*min(steps):continue
            stacks=[sorted(m for u,m in metal if abs(t-u)<=tolerance) for t in run]
            if not all(stacks) or all(s==stacks[0] for s in stacks):continue
            old=[sorted(m for u,m,v in reference if m not in SHELL and abs(t-u)<=tolerance) for t in run]
            if stacks==old:continue
            changes.append(dict(kind='continuity',lane='metal',ms=run[0],anchors=run,
                                before=old,after=stacks,families=[[name(m) for m in g] for g in stacks]))
    return sorted(changes,key=lambda a:a['ms'])


def levels(track):
    return 10*np.log10(1e-12+profile(track)[:,:,:2].mean(2).sum(1))


def review(source,audio,rows,labels,references):
    """References map names to (audio, map, provenance). Maps may be proxies."""
    validate(source,rows)
    if source.shape!=audio.shape or abs(audio).max()>=1:
        raise ValueError('Unaligned or clipped take')
    validate(audio,rows)
    src,trial=levels(source),levels(audio)
    # Discover probes directly from the original, including attacks absent
    # from every MIDI file. These can be shells or bleed, never auto-insert.
    rise=src[3:]-src[:-3]
    peaks=find_peaks(rise,height=5,distance=6)[0]+3
    metal=np.array([t for t,n,v in rows if n not in SHELL])
    floor=np.percentile(src,75)-14
    gaps=[int(i*10) for i in peaks if src[i]>floor
          and not np.any(abs(metal-i*10)<=55) and trial[i]-trial[i-3]<2]
    output={}
    for tag,(ref,events,provenance) in references.items():
        if ref.shape!=source.shape or not provenance:raise ValueError('Missing reference metadata')
        validate(ref,events)
        changes=event_diff(events,rows,labels)
        level=levels(ref)
        losses=[]
        for start in range(0,len(level)-49,25):
            s=slice(start,start+50)
            delta=np.mean(abs(src[s]-trial[s])-abs(src[s]-level[s]))
            if delta>1:
                losses.append(dict(ms=start*10,extra_error_db=float(delta)))
        output[tag]=dict(provenance=provenance,counts=dict(Counter(r['kind'] for r in changes)),
                         events=changes,weaker_windows=losses)
    pending=bool(gaps or any(r['events'] or r['weaker_windows'] for r in output.values()))
    status='incomplete' if not {'approved','previous'}<=set(output) else 'review' if pending else 'clear'
    return dict(status=status,source_probes_ms=gaps,comparisons=output)
