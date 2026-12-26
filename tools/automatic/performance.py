"""Conservative source-only performance edits in millisecond coordinates."""
import numpy as np
from refinement.loops import transients
from refinement.phase import suggestions
from refinement.review import soft_snare, attack
from grooves.context import compare, PITCHES

TOMS = PITCHES[2]
METAL = PITCHES[3]


def local_grid(anchors):
    """Estimate a subdivision from non-kick intervals, allowing skipped pulses."""
    a = np.unique(anchors)
    if len(a) < 4:
        return None
    d = np.diff(a)
    options = [v/n for v in d for n in range(1,5) if 120 <= v/n <= 400]
    if not options:
        return None
    def loss(p):
        return np.median(abs(d-p*np.rint(d/p))) + .01*abs(p-np.median(d)/2)
    return min(options,key=loss)


def collapse(a, pairs):
    """A repeated short pair with no independent bass reset is suspect."""
    drop = set()
    for t,u in pairs:
        if t < 35 or u+35 >= len(a):
            continue
        peers = [(j,k) for j,k in pairs if abs(j-t)<4000 and abs((k-j)-(u-t))<=8]
        if len(peers)<3:
            continue
        contrasts = [a[k:k+25,3].max()-a[j:j+25,3].max() for j,k in peers if k+25<len(a)]
        if np.median(contrasts)<5:
            continue
        rise = a[u:u+25,1].max()-a[u-16:u-5,1].mean()
        trough = a[t:t+35,0].max()-a[u-16:u-5,0].mean()
        if rise < 5 and trough < 8 and a[u:u+25,3].max() >= a[t:t+25,3].max()-1:
            if not any(j!=t and abs(t-j)<125 for j,k in pairs):
                drop.add(t)
    return drop


def separate(a, rows, kit):
    """Recover shell events in rapid passages including hits under cymbals."""
    out,changes = list(rows),[]
    def near(t,group):
        return min((abs(u-t) for u,n,v in out if n in group),default=100000)
    def add(t,n,v):
        item = (int(t),n,int(v))
        out.append(item)
        changes.append(item)
    candidates = []
    for t in map(int,transients(a)):
        if t<60 or t>=len(a)-80 or near(t,{38})<45:
            continue
        pk = a[t-4:t+32].max(0)
        rise = pk-a[t-26:t-7].mean(0)
        dense = sum(abs(u-t)<430 and n in {36,38}|TOMS for u,n,v in rows) >= 4
        if (pk[3]>-30 and pk[2]>-31 and rise[3]>10 and pk[1]<pk[3]+3
                and pk[2]-kit[t-4:t+32,2].max()>4
                and rise[4]>7 and (dense or near(t,{38})>85)):
            add(t-3,38,np.clip(100+3*(pk[3]+24),68,112))
        elif (near(t,{36}|TOMS)>32 and max(pk[1:3])>-38 and pk[0]<-30
              and pk[3]<-26 and pk[5]>-38 and rise[4]>5 and dense):
            candidates.append(t)
    for t in candidates:
        if any(58<=abs(t-u)<=115 for u in candidates) and near(t,TOMS)>52:
            add(t-4,47,90)
    # A bass tail can cross a new backbeat without a second kick.
    for t,n,v in list(out):
        if (n==36 and 45<=t<len(a)-40 and near(t,{38})<=12
                and a[t:t+32,1].max() < -29
                and a[t:t+32,1].max()-a[t-30:t-10,1].mean()<5):
            out.remove((t,n,v))
    # Fast snare/tom rolls can contain interleaved kick attacks.
    for t in map(int,transients(a)):
        if t<50 or t>=len(a)-70 or near(t,{36,38}|TOMS)<43:
            continue
        if sum(abs(t-u)<350 for u,n,v in changes)<3:
            continue
        pk = a[t:t+40].max(0)
        rise = a[t:t+18].max(0)-a[t-26:t-7].mean(0)
        if pk[0]>-23 and pk[1]>-28 and rise[1]>=7 and rise[4]>5 and pk[3]<-33:
            add(t-3,36,101)
        elif pk[2]>-30 and pk[3]>-34 and rise[3]>5 and rise[4]>6 and pk[1]<-32:
            add(t-3,38,76)
    return sorted(out),changes


def refine(curves, evidence):
    x,y,z = curves
    a = np.minimum(x,y)
    original = list(map(tuple,evidence['rows']))
    pairs = [(r['ms'],r['ms']+r['interval']) for r in evidence['loops']
             if r['kind']=='short kick pair']
    dropped = collapse(a,pairs)
    delayed = {r['ms'] for r in evidence['metal'] if r['kind']=='late accent'}
    rows = [(t,n,v) for t,n,v in original if not
            (n==36 and t in dropped or n in (24,25,42) and t in delayed)]
    kicks = [t for t,n,v in rows if n==36]
    anchors = [t for t,n,v in rows if n==38 or n in METAL]
    moved = {}
    for t in kicks:
        if not any(abs(t-u)<3000 for u in dropped):
            continue
        refs = sorted(set(u for u in anchors if abs(u-t)<1900))
        p = local_grid(refs)
        if p is None:
            continue
        for item in suggestions(x,y,refs,kicks,p):
            if item['ms']==t:
                moved[t]=item['proposed_ms']
    rows = [(moved.get(t,t) if n==36 else t,n,v) for t,n,v in rows]
    rows,added = separate(a,rows,z)
    # Re-check neighboring grooves without early bass artifacts.
    def near(t,group):
        return min((abs(u-t) for u,n,v in rows if n in group),default=100000)
    queries = []
    for t,n,v in rows:
        if n!=36 or t<50 or t>=len(x)-55 or near(t,{38}|TOMS)<=60:
            continue
        u = t-3+int(a[t-3:t+17,3].argmax())-7
        gap = float(attack(a,u)[0][3]-attack(z,u)[0][3])
        if gap>=3 and attack(a,u)[0][3]>-33 and soft_snare((x,y),u,-7):
            queries.append((u,1,gap))
    banks = sorted((t,j) for t,n,v in rows for j,g in enumerate(PITCHES) if n in g)
    repeated = compare(banks,queries,len(a))
    # A recurrent family match is also useful in drafts with dense hat detail.
    before = sorted((t,j) for t,n,v in original for j,g in enumerate(PITCHES) if n in g)
    repeated += compare(before,queries,len(a))
    weak = [(f['ms'],f['velocity']) for f in evidence['review'] if f.get('suggest')]
    for item in repeated:
        t = item['ms']
        ref = [a[p['ms']-30:p['ms']+60,3].max() for p in item['peers'] if p['hit']]
        relative = float(attack(a,t)[0][3]-np.median(ref))
        if soft_snare((x,y),t,relative):
            weak.append((t,int(np.clip(round(110+4.6*relative),50,90))))
    weak = sorted(set(weak))
    for t,v in weak:
        if near(t,{38}|TOMS)>55 and near(t,{36})<23:
            rows.append((t,38,v))
    hats = {r['ms']:r['state'] for r in evidence['review'] if r.get('extend')}
    result = sorted((t,(25 if hats[t]=='open' else 24) if n==42 and t in hats else n,v)
                    for t,n,v in rows)
    if len(set((t,n) for t,n,v in result))!=len(result):
        raise ValueError('Overlapping identical onsets')
    return result, dict(removed=sorted(set(original)-set(result)),
                        added=sorted(set(result)-set(original)),timing=moved,
                        paired=sorted(dropped),sustain=hats,weak=weak,fill=added)
