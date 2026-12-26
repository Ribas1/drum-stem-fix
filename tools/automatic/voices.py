"""Kit-conditioned spectrotemporal recognition, with a reject option."""
import numpy as np

TOM = {41,43,45,47,48,50}
LABEL = {42:'closed hat',44:'pedal hat',24:'partly open hat',25:'open hat',
         46:'open hat',49:'crash',57:'crash',51:'ride bow',59:'ride bow',
         53:'ride bell',52:'China',55:'splash',41:'low floor tom',
         43:'high floor tom',45:'low tom',47:'mid tom',48:'high mid tom',50:'high tom'}


def db(power):
    return 10*np.log10(np.maximum(power,1e-14))


def signature(clip,tom=False):
    """First 400 ms at 48 kHz. Normalize spectrum and decay independently."""
    if clip.shape != (19200,2) or not np.isfinite(clip).all():
        raise ValueError('Expected 400 ms of finite stereo samples at 48 kHz')
    x = clip.astype(float)
    frames = x.reshape(20,960,2)
    p = abs(np.fft.rfft(frames*np.hanning(960)[None,:,None],axis=1))**2
    if tom:
        s = x[:4800]*np.hanning(4800)[:,None]
        low = abs(np.fft.rfft(s,9600,axis=0)[11:69])**2
        spec = db(low.sum(1))
        spec = np.maximum(spec-spec.max(),-30)
        tone = np.sqrt(low.sum(1)/max(1e-14,low.sum()))
        return np.r_[spec, 75*tone]
    bands = np.array([4,8,14,22,32,46,64,80,100,124,152,186,226,272,310,350])
    bins = np.add.reduceat(p[:8],bands,axis=1)[:,:-1].mean(axis=0)
    spectrum = db(bins.sum(1))
    shape = np.maximum(spectrum-spectrum.max(),-42)
    pan = np.clip(db(bins[:,0])-db(bins[:,1]),-18,18)
    levels = db(p[:,80:320,:].mean(axis=(1,2)))
    decay = np.maximum(levels-levels[:5].max(),-36)
    return np.r_[shape,pan,decay*.7]


def fit(examples):
    groups = {}
    for note,clip in examples:
        if note in LABEL and np.std(clip)>1e-7:
            groups.setdefault(note,[]).append(signature(clip,note in TOM))
    return groups


def identify(bank,clip,tom=False):
    if np.std(clip)<1e-7:
        return None
    sig = signature(clip,tom)
    scores = {}
    for note,vectors in bank.items():
        if (note in TOM)!=tom:
            continue
        d = np.sqrt(np.mean((np.asarray(vectors)-sig)**2,axis=1))
        cost = float(np.min(d))
        key = LABEL[note]
        scores[key] = min(scores.get(key,(np.inf,0)),(cost,note))
    if len(scores)<2:
        return None
    (cost,note),(runner,_) = sorted(scores.values())[:2]
    return dict(note=note,label=LABEL[note],distance=round(cost,3),
                margin=round(runner-cost,3),confident=bool(cost<5 and runner-cost>.8))


def estimate_choke(high):
    """Report a sustained step down in treble power following an audible tail."""
    for t in range(90,len(high)-85,5):
        before = high[t-55:t-10]
        after = high[t+15:t+85]
        if (np.median(before)>-57 and np.ptp(before)<12 and
                np.percentile(after,90)<np.median(before)-16):
            edge = high[t-10:t+31]
            return int(t-9+np.argmin(np.diff(edge)))
    return None


def gestures(rows):
    sn = sorted((t,v) for t,n,v in rows if n in (37,38,40))
    if not sn:
        return []
    ref = np.percentile([v for t,v in sn],85)
    reports = []
    run = []
    for t,v in sn:
        if v < ref*.65:
            reports.append(dict(ms=t,kind='ghost'))
        if run and 12<=t-run[-1][0]<=42 and run[-1][1]<v*.9:
            reports.append(dict(ms=run[-1][0],kind='flam',end=t))
        if run and not 35<=t-run[-1][0]<=125:
            if len(run)>=3:
                reports.append(dict(ms=run[0][0],kind='roll',end=run[-1][0]))
            run = []
        run.append((t,v))
    if len(run)>=3:
        reports.append(dict(ms=run[0][0],kind='roll',end=run[-1][0]))
    return reports


def resonance(clip):
    # Use a short window to limit contamination from the next stroke in a roll.
    s = clip[480:4080]
    f = abs(np.fft.rfft(s*np.hanning(len(s))[:,None],12000,axis=0)[15:59]).mean(1)
    return int(60+4*np.argmax(f)),float(db(f.max()**2)-db(np.median(f)**2))


def snare_details(curves, rows):
    """Add quieter strokes only with a separate body and noise attack."""
    from scipy.signal import find_peaks
    x,y,z = curves
    a = np.minimum(x,y)
    sn = [u for u,k,v in rows if k==38]
    if not sn:
        return []
    level = np.median([a[u:u+25,3].max() for u in sn if 0<=u<len(a)-25])
    out = []
    attacks = a[:,3]+.5*a[:,4]
    for i in find_peaks(attacks,prominence=10,distance=18)[0]:
        t = int(i)-5
        if not 50<t<len(a)-60 or min(abs(t-u) for u in sn)<16:
            continue
        lead = any(17<=u-t<=42 for u in sn)
        if not lead and min(abs(u-t) for u in sn)<65:
            continue
        if any(abs(u-t)<30 and n in TOM|{36} for u,n,v in rows):
            continue
        pk = a[t-2:t+18].max(0)
        rise = pk-a[t-14:t-4].mean(0)
        if (level-19<pk[3]<level-4 and pk[2]>level-16 and pk[1]<pk[3]
                and rise[3]>10 and rise[4]>7 and rise[5]>5
                and pk[3]-z[t-3:t+14,3].max()>7):
            if not out or t-out[-1][0]>45:
                out.append((t,38,int(np.clip(94+3*(pk[3]-level),40,70))))
    # Recurrent pre-echoes can imitate a quiet grace strike at a fixed lag.
    leads = [min((q-t for q in sn if q>t),default=1000) for t,n,v in out]
    return [r for r,gap in zip(out,leads) if not
            (35<=gap<=45 and sum(abs(u-gap)<=3 for u in leads)>=3)]


def resolve(bank, audio, curves, notes, evidence, joint=None):
    """Classify a performance. Return proposed MIDI and per-hit alternatives."""
    source,clean = audio
    x,y,z = curves
    rows = sorted(list(map(tuple,notes))+snare_details(curves,notes))
    out,report = [],[]
    gaps = [e for e in evidence['metal'] if e['kind']=='sustain gap']
    crashes = [t for t,k,v in rows if k in (49,57)]
    for t,n,v in rows:
        k = n
        if n not in LABEL or t<50 or t+400>=len(x):
            out.append((t,n,v))
            continue
        clips = [s[t*48:t*48+19200] for s in (source,clean)]
        p,q = [identify(bank,c,n in TOM) for c in clips]
        if not p or not q:
            out.append((t,n,v))
            continue
        strong = p['confident'] and q['confident'] and p['label']==q['label']
        why = 'retain'
        event = dict(ms=t,initial=n,raw=p,clean=q)
        if n in TOM:
            (freq,contrast),(other,strength) = [resonance(c) for c in clips]
            event['hz'] = freq
            if strong:
                k,why = p['note'],'kit resonance'
            elif (abs(freq-other)<=8 and min(contrast,strength)>9 and 68<=freq<=205
                  and not any(abs(t-u)<40 and j==36 for u,j,_ in rows)):
                k = min(TOM,key=lambda j:abs(freq-{41:68,43:80,45:98,47:120,48:145,50:190}[j]))
                why = 'pitched resonance'
        else:
            next_hit = min([u-t for u,j,_ in rows if u>t+15 and j in LABEL and j not in TOM]+[1000])
            event['overlap'] = any(abs(t-u)<25 and j in TOM|{36,38} for u,j,_ in rows)
            if joint and event['overlap']:
                shell = min((abs(t-u),j) for u,j,_ in rows if j in TOM|{36,38})[1]
                raw,pre = [overlapping(joint,c,shell) for c in clips]
                event['joint'] = [raw,pre]
                if raw and pre and raw['confident'] and pre['confident'] and raw['label']==pre['label']:
                    p,q,strong = raw,pre,True
                else:
                    strong = False
            high = np.minimum(x[t-45:t+400,6:8],y[t-45:t+400,6:8]).mean(1)
            rise = float(high[45:85].max()-high[:35].mean())
            event['rise_db'] = round(rise,2)
            drop = float(high[285:345].mean()-high[60:105].mean())
            event['decay_db'] = round(drop,2)
            gap = any(t-65<=e['start']<=t+260 or e['start']<=t<e['end'] for e in gaps)
            occupied = any(abs(t-u)<700 for u in crashes)
            if (strong and rise>5 and p['distance']<3 and next_hit>=150
                    and p['note'] in (51,53,52,55,59) and not occupied
                    and (p['note']!=55 or (drop < -5 and next_hit>=300))):
                k,why = p['note'],'stereo signature'
            elif (not occupied and gap and next_hit>=165 and rise>=5 and drop>-6
                  and high[140:250].mean()>-44 and p['label']=='crash'):
                k,why = 49,'attack and sustained wash'
                crashes.append(t)
            elif (strong and p['note'] in (24,25,42,44,46) and n in (24,25,42)
                  and next_hit>300 and rise>5 and not occupied):
                k,why = p['note'],'hat signature'
            if k in (49,52,55,57,24,25,46):
                cut = estimate_choke(high[45:45+min(next_hit,400)])
                if cut:
                    event['choke_ms']=t+cut
        if k!=n and any(abs(u-t)<45 and j==k for u,j,vv in rows+out):
            k,why = n,'collision'
        out.append((t,k,v))
        report.append(dict(event,selected=k,reason=why))
    # Search for an overlooked crash at a shell onset, even during wash.
    if joint:
        for t,n,v in rows:
            if n not in joint or t<50 or t+400>=len(x):
                continue
            if any(j in LABEL and j not in TOM and abs(t-u)<65 for u,j,_ in out):
                continue
            raw,pre = [overlapping(joint,s[t*48:t*48+19200],n) for s in audio]
            if not (raw and pre and raw['confident'] and pre['confident']
                    and raw['label']==pre['label']=='crash'):
                continue
            attack = min(a[t:t+60,6:8].mean()-a[t-50:t-10,6:8].mean() for a in (x,y))
            gap = min((a[t+75:t+220,6:8]-z[t+75:t+220,6:8]).mean() for a in (x,y))
            if attack>4 and gap>7:
                out.append((t,raw['note'],min(105,v)))
                report.append(dict(ms=t,initial=None,selected=raw['note'],
                                   reason='masked crash',raw=raw,clean=pre))
    return sorted(out),report,gestures(out)


def overlap_models(samples):
    """Calibrate joint alternatives including a shell-only null model."""
    samples = list(samples)
    models = {}
    for shell in (36,38):
        mixtures = []
        null = []
        for n,b in samples:
            if n!=shell:
                continue
            null.append(signature(b))
            for k,c in samples:
                if k in LABEL and k not in TOM:
                    mixtures.extend((k,c+b*g) for g in (.45,1.,2.2))
        if null and mixtures:
            models[shell] = (fit(mixtures),np.stack(null))
    return models


def overlapping(models,clip,shell):
    if shell not in models:
        return None
    model,null = models[shell]
    r = identify(model,clip)
    if r:
        distance = np.sqrt(np.mean((null-signature(clip))**2,axis=1)).min()
        r['advantage'] = round(float(distance-r['distance']),3)
        r['confident'] = bool(r['confident'] and r['advantage']>1.)
    return r
