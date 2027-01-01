"""Review sparse residual flags against the original stereo drum recording."""
import numpy as np
from .performance_match import band, loss
from .phase_match import TOMS
from .cymbal_context import SHELL
from .recovery import validate

BANDS = (32, 75, 96, 130, 170, 235, 320, 520, 820, 1500, 3200, 6300, 11000, 16000)


def profile(x, length):
    """Three short frames at onset, body and early decay, before the next hit."""
    if length < 32 or length > 175:
        raise ValueError('Need 32 to 175 ms')
    span = min(45, length//2)
    starts = [0, (length-span)//2, length-span]
    frames = np.stack([x[(80+a)*48:(80+a+span)*48] for a in starts])
    win = np.hanning(span*48)
    spectrum = np.fft.rfft(frames*win[None,:,None], 4800, axis=1)
    power = (abs(spectrum)**2).sum(2)/(4800*(win@win))
    edges = np.round(np.array(BANDS)/10).astype(int)
    return 10*np.log10(1e-12+np.stack([power[:,a:b].sum(1)
                                       for a,b in zip(edges,edges[1:])],axis=1))


def fade(length, pre=4):
    ms = np.arange(360*48)/48-80
    return np.interp(ms,[-pre,4,length-min(24,length*.28),length],[0,1,1,0])[:,None]


def dynamics(x, lo, hi):
    y = band(x,lo,hi)
    vals = [np.mean(y[(80+a)*48:(80+b)*48]**2)
            for a,b in [(-65,-15),(-5,38),(40,90)]]
    return 10*np.log10(np.array(vals)+1e-12)


def classify(ref, old, kind, tag, neighbours):
    """The result authorizes a trial, never an unconditional replacement."""
    if kind=='tom':
        return 'tom colour'
    if tag=='possible extra':
        a,b=[dynamics(x,34,88) for x in (ref,old)]
        if (any(n in TOMS and abs(dt)<=15 for dt,n in neighbours)
                and b[1]-a[1]>5 and a[1]-a[0]<5):
            return 'reduce kick overlap'
        return 'retain kick'
    if tag=='possible layer':
        return 'existing cymbal' if any(n not in SHELL and abs(dt)<20
                                         for dt,n in neighbours) else 'hold'
    if kind not in ('kick','snare'):
        return 'hold'
    lo,hi=(35,95) if kind=='kick' else (155,245)
    a,b=[dynamics(x,lo,hi) for x in (ref,old)]
    click=dynamics(ref,850,3200)
    if a[1]-b[1]<4 or a[1]-a[0]<5 or a[1]<-58:
        return 'weak or ringing'
    if kind=='kick':
        return 'quiet kick' if click[1]-click[0]>5 else 'bass tail'
    # A quiet snare needs a short onset or reinforcement by a resonant body.
    if click[1]-click[0]<1 and a[1]-a[0]<12:
        return 'no clear onset'
    return 'quiet snare'


def options(ref,old,action,length,samples):
    f=fade(length)
    if action=='tom colour':
        for lo,hi in [(42,95),(80,144),(117,205),(180,330),(340,800),(750,2000)]:
            z=band(old,lo,hi)
            ratio=np.sqrt(np.sum((band(ref,lo,hi)*f)**2)/(np.sum((z*f)**2)+1e-15))
            for scale in (.55,1.):
                yield old+z*f*scale*np.clip(ratio-1,-.38,.42)
    elif action=='reduce kick overlap':
        # Test short attenuation separately from sustain to protect tom resonance.
        for lo,hi in [(30,78),(30,99),(32,64)]:
            z=band(old,lo,hi)
            for stop in sorted({min(50,length),min(85,length),length}):
                for depth in (.2,.4,.6,.8):
                    yield old-depth*z*fade(stop)
        # If both instruments share the onset, compensate only in the
        # tom range where the reference is stronger than the current mix.
        bottom=band(old,30,82)
        for low,high in [(95,151),(125,205),(175,295)]:
            z=band(old,low,high)
            ratio=np.sqrt(np.sum((band(ref,low,high)*f)**2)/(np.sum((z*f)**2)+1e-15))
            for depth in (.2,.45,.65):
                yield old-depth*bottom*fade(min(length,70))+f*z*np.clip(ratio-1,-.28,.32)
    elif action=='existing cymbal':
        for lo,hi in [(4500,16000),(8000,16000),(300,2300)]:
            z=band(old,lo,hi)
            ratio=np.sqrt(np.sum((band(ref,lo,hi)*f)**2)/(np.sum((z*f)**2)+1e-15))
            yield old+f*z*np.clip(ratio-1,-.35,.4)
    if action not in ('quiet snare','quiet kick','existing cymbal'):
        return
    note={'quiet snare':38,'quiet kick':36,'existing cymbal':49}[action]
    if note not in samples:
        return
    lo,hi={38:(155,245),36:(35,95),49:(5500,15500)}[note]
    z=np.zeros_like(old)
    z[80*48:(80+length)*48]=samples[note][:length*48]
    z*=fade(length,0.01)
    if note==49:
        z=band(z,4200,17500)*f
    level=lambda x: np.sum((band(x,lo,hi)*f)**2)
    ratio=np.sqrt(max(0,level(ref)-level(old))/(level(z)+1e-15))
    for scale in (.4,.65,.85):
        add=z*ratio*scale
        if abs(add).max()<.09:
            yield old+add
            if note==38:
                # A coincident cymbal can already provide the full treble attack.
                yield old+band(add,95,1600)*f


def review(source,previous,rows,flags,samples,protected=()):
    """Return a new audio candidate and one record per flag. No MIDI edits."""
    for x in (source,previous):
        validate(x,rows)
    if source.shape!=previous.shape or any(lo<0 or hi<lo for lo,hi in protected):
        raise ValueError('Misaligned or invalid lock')
    if any(n not in (36,38,49) or sample.ndim!=2 or sample.shape[1]!=2
           or len(sample)<165*48 or not np.isfinite(sample).all()
           for n,sample in samples.items()):
        raise ValueError('Invalid isolated reference')
    out=previous.copy()
    report=[]
    for t,kind,tag in flags:
        record=dict(time=t,kind=kind,flag=tag,accepted=False)
        report.append(record)
        if t<80 or (t+280)*48>len(source):
            record['decision']='boundary'
            continue
        near=[(u-t,n) for u,n,v in rows if -210<u-t<250]
        if tag=='possible extra' and not any(n==36 and abs(dt)<=15 for dt,n in near):
            record['decision']='different onset'
            continue
        gap=min([165]+[dt-7 for dt,n in near if n in SHELL and dt>22])
        if tag=='possible layer':
            gap=min([gap]+[dt-5 for dt,n in near if n not in SHELL and dt>22])
        gap=min([gap]+[a-t-1 for a,b in protected if a>t])
        if gap<32 or any(t-4<=b and t+gap>=a for a,b in protected):
            record['decision']='protected or too short'
            continue
        s=slice((t-80)*48,(t+280)*48)
        ref,old=source[s],out[s]
        action=classify(ref,old,kind,tag,near)
        record.update(decision=action,length=gap)
        focus={'tom':slice(0,9),'kick':slice(0,4),'snare':slice(3,9),
               'crash':slice(7,None)}[kind]
        target=profile(ref,gap)[:,focus]
        def score(x):
            return float(abs(profile(x,gap)[:,focus]-target).mean())
        def errors(x):
            return loss(ref,x,'metal' if kind=='crash' else kind)
        before=score(old)
        colour,amp=errors(old)
        record.update(before=before,after=before)
        winner=None
        threshold=before
        # Audit each intersecting note at its own onset. The nearest kick
        # and tom can differ by only a few ms and still have different tails.
        checks=[]
        for dt,n in near:
            if dt<-203 or dt>=gap or t+dt<80 or (t+dt+280)*48>len(out):
                continue
            voice='tom' if n in TOMS else {36:'kick',38:'snare'}.get(n,'metal')
            if dt==0 and voice==kind:
                continue
            rs=slice((t+dt-80)*48,(t+dt+280)*48)
            checks.append((dt,voice,source[rs],out[rs],loss(source[rs],out[rs],voice)[0]))

        def safe(option):
            for dt,voice,original,render,prior in checks:
                test=render.copy()
                a=max(0,dt)*48
                b=min(360,360+dt)*48
                test[a-dt*48:b-dt*48]=option[a:b]
                if loss(original,test,voice)[0]>prior+.0001:
                    return False
            return True

        for idx,candidate in enumerate(options(ref,old,action,gap,samples)):
            if not np.isfinite(candidate).all() or abs(candidate).max()>=.995:
                continue
            cost=score(candidate)
            if cost+.012>=threshold:
                continue
            tone,volume=errors(candidate)
            if tone>colour+.003 or volume>amp+.2:
                continue
            if action=='reduce kick overlap' and loss(ref,candidate,'tom')[0]>loss(ref,old,'tom')[0]+.01:
                continue
            if action=='tom colour' and any(n==36 and abs(dt)<22 for dt,n in near):
                if loss(ref,candidate,'kick')[0]>loss(ref,old,'kick')[0]+.01:
                    continue
            if action=='existing cymbal' and idx>=3 and cost>before-.25:
                continue
            if not safe(candidate):
                continue
            threshold=cost
            winner=candidate
            record.update(accepted=True,after=cost,option=idx)
        if winner is not None:
            out[s]=winner
    return out,report
