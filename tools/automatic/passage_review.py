"""Private M43 review. No edits to audio or MIDI."""
import numpy as np
from . import song_attacks as sa


def trace(clip):
    """4 ms hops, 12 ms spectral windows, eight stereo treble bands."""
    if clip.shape != (15360,2) or not np.isfinite(clip).all():
        raise ValueError('Expected finite stereo 320 ms clip')
    frames = np.lib.stride_tricks.sliding_window_view(clip[7680:],576,axis=0)[::192]
    mag = abs(np.fft.rfft(frames*np.hanning(576),axis=-1)[:,:,42:234])
    power = (mag.reshape(len(mag),2,8,24)**2).mean(-1).reshape(len(mag),16)
    return power/max(1e-8,power[:7].mean())


def evidence(training, query):
    """Excess treble growth above a similar attack's expected decay."""
    if len(training)<8 or query[:7].mean()<.1:
        return None
    samples = np.stack(training)
    # Choose peers by onset and early decay only, before a possible repeat.
    def onset(z):
        return np.log(.04+z[...,:8,:].reshape(*z.shape[:-2],2,4,16).mean(-2))
    distance = np.mean(abs(onset(samples)-onset(query)),axis=(1,2))
    peers = samples[np.argsort(distance)[:24]]
    def changes(z):
        smooth = np.lib.stride_tricks.sliding_window_view(z,4,axis=-2).mean(-1)
        level = np.log(.012+smooth)
        return level[...,9:26,:]-level[...,4:21,:]
    delta = changes(query)
    reference = changes(peers)
    center = np.median(reference,axis=0)
    spread = np.maximum(.25,1.4826*np.median(abs(reference-center),axis=0))
    residual = (delta-center)/spread
    broad = np.clip(residual,-2,5).mean(1)
    growth = np.clip(delta,-1.5,2).mean(1)
    support = np.mean(delta>.1,axis=1)
    score = np.minimum(broad, growth*4) * np.sqrt(support)
    # A still-building first attack is not evidence of a second strike.
    energy = np.lib.stride_tricks.sliding_window_view(query.mean(1),4).mean(-1)
    valid = (energy[4:21]<.70) & (energy[9:26]-energy[4:21]>.06)
    score = np.where(valid,score,0.)
    i = int(score.argmax())
    return int(4*(i+10)),float(score[i]),float(support[i])


def references(source, rows, labels, protected=()):
    data = sa.isolated(source, rows, labels, protected)
    curves = [trace(source[(t-160)*48:(t+160)*48]) for t,*_ in data]
    for train,test in sa.folds(data):
        for i in test:
            t,key,_,_ = data[i]
            peers = [curves[j] for j in train if data[j][1]==key]
            if len(peers)>=8:
                yield t,key,peers,curves[i]


def context(source,t):
    """Band energies over a 1.2 second passage, excluding the tested attack."""
    start = t*48
    clip = source[start-28800:start+28800]
    frames = clip.reshape(30,1920,2)
    power = abs(np.fft.rfft(frames*np.hanning(1920)[None,:,None],axis=1))**2
    bands = np.stack([power[:,a:b].mean((1,2)) for a,b in
                      [(2,10),(10,100),(100,320),(320,640)]],axis=1)
    z = np.log(1e-8+np.vstack((bands[:14],bands[19:])))
    return (z-np.median(z,axis=0)).ravel()


def passage_votes(source, rows, labels, protected=()):
    """Agreement of other kick passages with each target layer."""
    from scipy.spatial.distance import cdist
    locks = list(protected)
    data = [(*r,context(source,r[0])) for r in sa.examples(source,rows,labels,locks)
            if r[0]>=600 and (r[0]+600)*48<=len(source)
            and not any(r[0]+600>=a and r[0]-600<=b for a,b in locks)]
    result = {}
    for train,test in sa.folds(data):
        start = data[test[0]][0]//10000*10000
        phase = np.array([(data[i][0]-start) % 50000 for i in train])
        train = train[(phase>=11200)&(phase<48800)]
        if len(train)<8:
            continue
        def distance(z):
            return cdist(z[test],z[train])/np.sqrt(z.shape[1])
        surroundings = distance(np.stack([r[5] for r in data]))
        for j,key in enumerate(('tom','cymbal')):
            desc = np.stack([r[3+j] for r in data])
            std = np.maximum(desc[train].std(0),.001)
            acoustic = distance(desc/std)
            y = np.array([bool(data[i][1+j]) for i in train])
            for i,a,b in zip(test,acoustic,surroundings):
                peers = np.argsort(a/max(np.median(a),1e-6)+
                                   .55*b/max(np.median(b),1e-6))[:5]
                result[data[i][0],key] = int(y[peers].sum())
    return result


def tier(kind, score, votes):
    """Ordinal review priority. These scores are not probabilities."""
    if kind=='cymbal':
        high = votes>=4 and score>.65
    elif kind=='tom':
        high = votes>=1 and score>1.
    elif kind=='centered tom':
        high = votes>=1 and score>1.1
    elif kind=='repeat':
        high = score>1.1 and votes>=12
    else:
        return 'diagnostic'
    return 'candidate' if high else 'hold'


def review(source, rows, labels, protected=()):
    """Select a private shortlist. This function never calls a renderer."""
    rows,locks = list(rows),list(protected)
    votes = passage_votes(source,rows,labels,locks)
    report = dict(candidate=[],hold=[],diagnostic=[])
    for t,kind,s in sa.review(source,rows,labels,locks):
        name = 'tom' if 'tom' in kind else kind
        count = votes.get((t,name),0)
        report[tier(kind,s,count)].append(dict(ms=t,kind=kind,score=s,
                                               peer_votes=count))
    for t,key,training,query in references(source,rows,labels,locks):
        r = evidence(training,query)
        if r is None or r[1]<=1.:
            continue
        offset,s,support = r
        count = round(16*support)
        report[tier('repeat',s,count)].append(dict(ms=t+offset,kind='repeat',
            family=key,score=s,rising_bands=count,anchor=t))
    for queue in report.values():
        queue.sort(key=lambda hit:hit['ms'])
    return report
