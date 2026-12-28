"""Offline performance refinement. Input notes and output notes use integer ms.

Source-only analysis, independent of render, kit preset and song identity.
"""
from collections import defaultdict
import numpy as np
from scipy import signal

TOMS = (41,43,45,47,48,50)
HATS = (24,25,42,46)



def validate(source, rows):
    if (source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != 'f'
            or len(source)<4800 or not np.isfinite(source).all()):
        raise ValueError('Expected stereo 48 kHz float recording')
    seen = set()
    for t,n,v in rows:
        if not all(isinstance(z,(int,np.integer)) for z in (t,n,v)):
            raise ValueError('Use integral milliseconds, notes and velocities')
        if not (0<=t*48<len(source) and 0<=n<=127 and 1<=v<=127) or (t,n) in seen:
            raise ValueError('Invalid event')
        seen.add((t,n))


def filt(x, low, high):
    sos = signal.butter(3,(low,high),btype='bandpass',fs=48000,output='sos')
    return signal.sosfilt(sos,x).astype('f')


def db(a):
    return float(10*np.log10(1e-14+np.mean(a*a))) if len(a) else -140.


def window(x,t,left,right):
    return x[max(0,t+left)*48:max(0,t+right)*48]


def pitch(x,t):
    chunk = window(x,t,0,70)
    if len(chunk)<3360:
        return 0,-140.
    spectrum = np.abs(np.fft.rfft(chunk*np.hanning(len(chunk)),9600))
    j = 16+int(np.argmax(spectrum[16:60]))
    return j*5,float(20*np.log10(spectrum[j]/840+1e-10))


def similarity(x,t,u):
    """Normalized correlation allowing up to 10 ms of onset uncertainty."""
    a,b = window(x,t,-2,115),window(x,u,-12,125)
    if len(a)!=5616 or len(b)!=6576:
        return 0.
    num = signal.correlate(b,a,mode='valid',method='fft')
    squares = np.r_[0.,np.cumsum(b.astype(float)**2)]
    den = np.sqrt((squares[len(a):]-squares[:-len(a)])*np.dot(a,a))
    return float(np.max(num/np.maximum(den,1e-10)))


def nearby(ts,t,limit):
    return [int(u) for u in ts if abs(u-t)<=limit]


def cluster_members(ts, radius, count):
    return {t for t in ts if len(nearby(ts,t,radius))>=count}


def refine(source, events, dynamics=True, *, clean=None, preserved=()):
    """Return a new event list and an auditable decision report."""
    rows = sorted(tuple(row) for row in events)
    validate(source,rows)
    if clean is not None:
        validate(clean,())
        if clean.shape != source.shape:
            raise ValueError('Preclean must align with the original')
    preserved = tuple(preserved)
    lanes = defaultdict(list)
    for t,n,v in rows:
        lanes[n].append(t)
    mono = source.mean(1)
    low = filt(mono,34,95)
    body = filt(mono,145,330)
    shell = filt(mono,140,950)
    crack = filt(mono,800,3500)
    treble = filt(mono,6500,15000)
    side = filt((source[:,0]-source[:,1])*.5,6500,15000)
    def energy(x,t,l=0,r=70):
        return db(window(x,t,l,r))
    kicks,snares = lanes[36],lanes[38]
    toms = sorted(t for n in TOMS for t in lanes[n])
    crashes = [t for n in (49,51,52,55,57,59) for t in lanes[n]]
    ref = {}
    for n,x in [(36,low),(38,body)]:
        levels = [energy(x,t) for t in lanes[n] if energy(x,t)>-65]
        if len(levels)>=10:
            ref[n] = float(np.median(levels))

    log = []
    notes = {(t,n):v for t,n,v in rows}
    def edit(t,n,reason,new=None,**evidence):
        before = notes.pop((t,n),None)
        if new:
            if (new[0],new[1]) in notes:
                raise ValueError('Duplicate after edit')
            notes[new[:2]]=new[2]
        log.append(dict(ms=t,note=n,before=before,after=new,reason=reason,**evidence))

    # Do not let a broad low-frequency tom trigger a second kick.
    for t in kicks:
        if 36 not in ref or t<80 or t+100>=len(source)/48:
            continue
        level = energy(low,t)
        weak = level-ref[36]
        rise = level-energy(low,t,-70,0)
        if weak < -16 and (nearby(toms,t,15) or
                            (rise<2 and energy(body,t)<ref[36]-24)):
            edit(t,36,'unsupported kick',relative_db=round(weak,2))
    kicks = [t for t in kicks if (t,36) in notes]

    # A roll can be obscured by coincident kicks. Use several same-song
    # snare references, including onsets on both sides or at a roll ending.
    pairs = [u for u in snares if nearby(kicks,u,12)]
    controls = [u for u in kicks if not nearby(snares+toms,u,100)]
    added = []
    for t in kicks:
        if nearby(snares+toms,t,60) or 38 not in ref:
            continue
        peers = nearby(pairs,t,1600)
        if len(peers)<3 or energy(body,t)<ref[38]-6:
            continue
        # Insist on separation from kick-only candidates in this recording.
        # With no usable comparison, leave the input untouched.
        comparison = [u for u in nearby(controls,t,16000) if abs(u-t)>120]
        if len(comparison)<3:
            continue
        def ratio(u):
            return energy(body,u,25,100)-energy(low,u,0,80)
        floor = np.percentile([ratio(u) for u in comparison],25)
        separation = ratio(t)-floor
        if separation<4:
            continue
        scores = sorted((similarity(shell,t,u),u) for u in peers)
        matches = [u for score,u in scores if score>=.85]
        if len(matches)<3:
            continue
        # A kick can dominate the correlations even when the snare is absent.
        # Compare body and noise decay separately, excluding the initial click.
        contrast = [energy(x,t,a,b)-np.median([energy(x,u,a,b) for u in matches])
                    for x in (body,crack) for a,b in ((25,65),(65,130))]
        if min(contrast)<-2.5 or max(contrast)>3.5:
            continue
        delays = [u-min(nearby(kicks,u,12),key=lambda j:abs(j-u)) for u in matches]
        onset = max(0,t+int(round(np.median(delays))))
        if onset*48>=len(source) or nearby(snares+added+list(preserved),onset,55):
            continue
        added.append(onset)
        volume = int(round(np.median([notes[u,38] for u in matches])))
        edit(onset,38,'concurrent snare',(onset,38,volume),peers=len(matches),separation_db=round(float(separation),2),
             correlation=round(scores[-3][0],3))

    # A downward ringing fundamental is evidence for a tom rather than
    # a snare. Avoid short, low-energy or already layered hits.
    ringing = []
    for t in snares:
        if nearby(kicks+toms,t,190) or nearby([u for u in snares if u!=t],t,175):
            continue
        f = [pitch(mono,t+i) for i in (0,70,140,210)]
        if (110<=f[0][0]<=155 and 90<=f[-1][0]<=f[0][0]-10
                and all(abs(q[0]-p[0])<=20 for p,q in zip(f,f[1:]))
                and 38 in ref and min(q[1] for q in f)>ref[38]-9 and f[3][1]>f[0][1]-9):
            ringing.append(t)
            edit(t,38,'ringing tom',(t,47,notes[t,38]),hz=[q[0] for q in f])

    # Require both views to locate an isolated onset and a falling pitch
    # below a preceding tom. The preclean is corroboration, not ground truth.
    if ringing and clean is not None:
        from .audit import candidates, isolated_prompts
        current = [(t,n,v) for (t,n),v in notes.items()]
        views = [candidates(x,current,preserved=preserved) for x in (source,clean)]
        other = clean.mean(1)
        for t in isolated_prompts(*views,current,preserved):
            previous = [u for u in ringing if 300<=t-u<=650]
            if not previous:
                continue
            u = max(previous)
            contours = [[pitch(x,t+i) for i in (0,70,140,210)] for x in (mono,other)]
            if not all(90<=f[0][0]<=pitch(x,u)[0]-5 and 80<=f[-1][0]<=f[0][0]-10
                       and all(-20<=b[0]-a[0]<=5 for a,b in zip(f,f[1:]))
                       and min(v for _,v in f)>pitch(x,u)[1]-12
                       for x,f in zip((mono,other),contours)):
                continue
            delta = contours[0][0][1]-pitch(mono,u)[1]
            v = int(np.clip(notes[u,47]+np.clip(round(delta*2),-12,8),1,127))
            edit(t,45,'descending tom',(t,45,v),hz=[q[0] for q in contours[0]])

    # Require a run of kick-synchronous, centered, abruptly decaying
    # high-frequency clicks. Avoid broad stereo tails and crash accents.
    hat_levels = [energy(treble,t,0,30) for t,n,v in rows if n in HATS]
    typical = float(np.median(hat_levels)) if hat_levels else -140.
    dry = []
    for t,n,v in rows:
        if n not in HATS or not nearby(kicks,t,10) or nearby(crashes+snares+toms,t,50):
            continue
        attack = energy(treble,t,0,30)
        tail = energy(treble,t,45,125)
        width = energy(side,t,0,85)-energy(treble,t,0,85)
        if (attack>max(-80,typical-23) and width<-19 and tail-attack<-12 and tail<typical-10):
            dry.append(t)
    muted = cluster_members(sorted(set(dry)),4000,10)
    # Independent strokes in a busy pattern are evidence of an actual hat.
    hats = [t for t,n,v in rows if n in (*HATS,44)]
    linked = {t for t in hats if nearby(kicks,t,10)}
    def locked(t):
        local = nearby(hats,t,3800)
        return hats.count(t)==1 and sum(u in linked for u in local)>=.9*len(local)
    muted = {t for t in muted if locked(t)}
    for t,n,v in rows:
        if n in HATS and t in muted and v>60:
            edit(t,n,'kick-linked hat',(t,42,min(55,round(v*.46))))

    if dynamics:
        for (t,n),v in list(notes.items()):
            if n not in ref or v<80 or nearby(toms,t,50):
                continue
            if (n==38 and nearby(kicks,t,60)) or (n==36 and nearby(snares+added,t,60)):
                continue
            delta = energy(low if n==36 else body,t)-ref[n]
            if abs(delta)<1.5 or abs(delta)>12:
                continue
            new = int(np.clip(v+np.clip(round(delta*1.9),-16,9),1,127))
            if v!=new:
                edit(t,n,'relative dynamics',(t,n,new),relative_db=round(delta,2))
    result = sorted((t,n,v) for (t,n),v in notes.items())
    validate(source,result)
    return result,log


def timing_review(events):
    """Report unusual clustered kicks before a snare without moving notes.

    Compare the lead-in to nearby snare hits with similar preceding kicks.
    A deliberate flourish is a valid outlier, so this is strictly advisory.
    """
    kicks = sorted(t for t,n,_ in events if n==36)
    anchors = sorted(t for t,n,_ in events if n==38)
    def lead(t):
        return [t-u for u in kicks if 30<=t-u<=900]
    def compact(row):
        return len(row)>=3 and row[-3]-row[-1]<=200 and row[-1]<=125
    reports = []
    for t in anchors:
        row = lead(t)
        if not compact(row) or len(row)<5:
            continue
        peers = []
        for u in nearby(anchors,t,18000):
            if abs(u-t)<1000:
                continue
            other = lead(u)
            if len(other)<3:
                continue
            if all(abs(a-b)<=45 for a,b in zip(row[:3],other[:3])):
                peers.append((u,compact(other)))
        if len(peers)>=3 and sum(int(flag) for _,flag in peers)*4<len(peers):
            reports.append(dict(anchor=t,kicks=[t-d for d in row[-3:]],
                                references=[u for u,flag in peers if not flag]))
    return reports


def cymbal_review(events):
    """Report close pairs across articulations, leaving simultaneous hits alone."""
    metal = sorted((t,n) for t,n,_ in events if n in (*HATS,44,49,51,52,53,55,57,59))
    return [dict(first=a,second=b,interval_ms=b[0]-a[0])
            for a,b in zip(metal,metal[1:]) if 15<b[0]-a[0]<=75]


def tom_review(source,events):
    """Flag kick-coincident toms with no distinct low-mid or stereo tail.

    Compare against isolated kick envelopes from this recording. This is
    advisory because a damped tom may be very short, or effectively mono.
    """
    rows = list(events)
    validate(source,rows)
    kicks = [t for t,n,_ in rows if n==36]
    shells = [t for t,n,_ in rows if n in (*TOMS,38)]
    isolated = [t for t in kicks if not nearby(shells,t,110)]
    if len(isolated)<12:
        return []
    mid = source.mean(1)
    low = filt(mid,34,95)
    body = filt(mid,100,260)
    side = filt((source[:,0]-source[:,1])*.5,100,260)

    def profile(t):
        return [db(window(x,t,a,b)) for x,a,b in (
            (low,0,85),(body,85,180),(side,0,85),(side,85,180))]

    ref = np.median([profile(t) for t in isolated],axis=0)
    if ref[0]<-65:
        return []
    result = []
    for t,n,v in sorted(rows):
        if n not in TOMS or not nearby(kicks,t,20) or (t+180)*48>len(source):
            continue
        bass,tail,width,late = profile(t)
        if (bass>=ref[0]-7 and tail<=ref[1]+7 and width<=ref[2]+12
                and late<=ref[3]+12 and tail-bass<=-19):
            result.append(dict(ms=t,note=n,tail_relative_db=round(tail-bass,2)))
    return result
