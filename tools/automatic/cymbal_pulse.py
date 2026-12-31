"""Periodic cymbal evidence, 48 kHz stereo. Times are integer milliseconds."""
from collections import Counter
import numpy as np
from scipy.signal import butter,sosfilt,sosfiltfilt
from .cymbal_decay import profile, envelope, _db
from .cymbal_context import SHELL
from .cymbal_audit import _aligned


def runs(times):
    """Trace locally repeating intervals without filling missing beats."""
    times = sorted(set(times))
    found = set()
    for i,t in enumerate(times):
        for u in times[i+1:]:
            if u-t>1400:
                break
            if u-t<180:
                continue
            seq = [t,u]
            while True:
                period = (seq[-1]-t)/(len(seq)-1)
                expected = seq[-1]+period
                j = np.searchsorted(times,expected)
                v = min(times[j-1:j+1],key=lambda z:abs(z-expected))
                if abs(v-expected)>max(18,.045*period):
                    break
                seq.append(v)
            if len(seq)>=4:
                found.add(tuple(seq))
    used = set()
    for seq in sorted(found,key=lambda a:(-len(a),a)):
        if not used.intersection(seq):
            used.update(seq)
            yield seq


def plan(source,rows,labels,protected=()):
    _aligned(rows,source)
    p = profile(source)
    high = _db(p[:,3:,:2].sum(1).mean(1))
    level = envelope(p)
    clusters = {}
    for t,n,v in sorted(rows):
        if n in SHELL:
            continue
        if not clusters or t-last>=32:
            last = t
            clusters[t] = []
        clusters[last].append((t,n,v))
    strong,weak = {},set()
    for t in clusters:
        i = round(t/10)
        if i<40 or i+50>=len(level) or any(abs(u-t)<700 for u in protected):
            continue
        before = np.median(high[i-7:i-1])
        attack = np.mean(high[i:i+5])
        body = np.mean(high[i+5:i+16])
        if max(attack,body)-before>=5 and body>-58 and attack-body<7:
            strong[t] = float(level[i+4:i+16].mean())
        kick = any(abs(t-u)<20 and n in (35,36) for u,n,v in rows)
        if max(attack,body)-before<1 and (max(high[i:i+5])-before<3 or
                (kick and max(high[i+1:i+5])<before)):
            weak.add(t)
    report = []
    phrases = []
    end = -1
    for series in sorted(runs(strong)):
        if series[0]<end+400:
            continue
        end = series[-1]
        for part in np.array_split(series,int(np.ceil(len(series)/7))):
            phrases.append(part.tolist())
    for seq in phrases:
        if any(abs(u-t)<700 for u in protected for t in seq):
            continue
        anchors = [(n,v) for t in seq for _,n,v in clusters[t] if labels.get(n)=='crash']
        dominant = Counter(n for n,v in anchors).most_common(1)
        replace = bool(dominant and dominant[0][1]>=max(2,len(seq)*.3)
                       and np.std([strong[t] for t in seq])<3)
        old,new = [],[]
        if replace:
            note = dominant[0][0]
            velocity = np.median([v for n,v in anchors if n==note])
            reference = np.median([strong[t] for t in seq if any(n==note for _,n,v in clusters[t])])
            for t in seq:
                group = clusters[t]
                if any(labels.get(n)!='crash' and not labels.get(n,'').endswith('hat') for _,n,v in group):
                    continue
                old.extend(group)
                new.append((t,note,int(np.clip(round(velocity+2*(strong[t]-reference)),1,127))))
            for t in sorted(weak):
                if seq[0]<t<seq[-1] and len(clusters[t])==1 and labels.get(clusters[t][0][1],'').endswith('hat'):
                    old.extend(clusters[t])
        report.append(dict(times=list(seq),old=old,new=new))
    return sorted(report,key=lambda r:r['times'][0])


def update(rows,groups):
    result = set(map(tuple,rows))
    for group in groups:
        result.difference_update(map(tuple,group['old']))
        result.update(map(tuple,group['new']))
    return sorted(result)


def bands(x):
    return np.stack([sosfilt(butter(3,band,fs=48000,btype='bandpass',output='sos'),x,axis=0)
                     for band in ((3500,7300),(8000,16000))])


def measure(filtered,times):
    return np.stack([np.stack([_db(np.mean(filtered[:,(t+a)*48:(t+b)*48]**2,axis=(1,2)))
                               for a,b in ((-70,-18),(0,50),(50,180))],axis=1)
                     for t in times],axis=1)


def shape(source,render,shell,times):
    """Fit bounded attack and pre-strike attenuation without boosting the tail."""
    metal = render-shell
    hi = sosfiltfilt(butter(4,7450,fs=48000,btype='high',output='sos'),metal,axis=0)
    target = measure(bands(source),times)
    gain = np.zeros_like(target)
    result = render
    grid = np.arange(len(render))/48
    for _ in range(5):
        gain = np.clip(gain+.72*(target-measure(bands(result),times)),[-8,-2,-1],[0,8,3])
        result = shell.copy()
        for controls,part in zip(gain,(metal-hi,hi)):
            db = np.zeros(len(render))
            for i,(t,(tail,attack,body)) in enumerate(zip(times,controls)):
                gap = t-times[i-1] if i else 750
                start = min(325,max(35,gap-250))
                sl = slice(max(0,(t-start)*48),(t+195)*48)
                db[sl] += np.interp(grid[sl]-t,[-start,-start*.43,-10,0,6,36,68,132,195],
                                    [0,tail*.45,tail,0,attack,attack,body,body,0])
            result += part*10**(db[:,None]/20)
    return result


def review(source,base,shell,trial,rows,groups):
    _aligned(rows,source,base,shell,trial)
    result = base.copy()
    kept,report = [],[]
    for i,r in enumerate(groups):
        ticks = r['times']
        left = ticks[0]-350
        right = ticks[-1]+440
        if i:
            left = max(left,(groups[i-1]['times'][-1]+ticks[0])//2)
        if i+1<len(groups):
            right = min(right,(groups[i+1]['times'][0]+ticks[-1])//2)
        sl = slice(left*48,right*48)
        times = [t-left for t in ticks]
        x,a = source[sl],base[sl]
        window = np.interp(np.arange(len(a))/48,[0,45,right-left-75,right-left],[0,1,1,0])[:,None]
        ref = bands(x)
        target = measure(ref,times)
        extras = [t-left for t,n,v in r['old'] if t not in ticks and
                  all(abs(t-u)>80 for u in ticks)]
        def offbeat(f):
            if not extras:
                return 0.
            def rises(z):
                power = lambda t,a,b: _db(np.mean(z[:,(t+a)*48:(t+b)*48]**2,axis=(1,2)))
                return np.stack([power(t,12,65)-power(t,-60,-10) for t in extras])
            return float(np.mean(abs(rises(f)-rises(ref))))
        def error(y):
            f = bands(y)
            energy = lambda p: _db(np.mean(p[:,:len(a)//960*960].reshape(2,-1,960,2)**2,axis=(2,3)))
            return np.mean(abs(energy(f)-energy(ref))),np.mean(abs(measure(f,times)-target)),offbeat(f)
        initial = error(a)
        best,kind,choice = 0.,'keep',a
        scores = {}
        for tag,raw in [('shape',base),('pattern',trial)]:
            if tag=='pattern' and not r['new']:
                continue
            b = a+window*(shape(x,raw[sl],shell[sl],times)-a)
            full,hit,extra = error(b)
            score = .55*(initial[0]-full)+.45*(initial[1]-hit)
            if extras:
                score = .75*score+.25*(initial[2]-extra)
            scores[tag] = float(score)
            if (score>best+.05 and full<initial[0] and hit<initial[1]
                    and np.max(abs(b))<1):
                best,kind,choice = score,tag,b
        if kind=='pattern':
            kept.append(r)
        result[sl] = choice
        report.append(dict(times=ticks,kind=kind,scores=scores,start=left,end=right))
    final = update(rows,kept)
    _aligned(final,result)
    return result,final,report
