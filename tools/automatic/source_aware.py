"""M14 post-transcription pass. All times are milliseconds, audio is stereo 48 kHz."""
import numpy as np
from scipy import signal

HATS = {24, 25, 42, 44, 46}
CRASHES = {49, 51, 52, 53, 55, 57, 59}


def band(x, lo, hi):
    sos = signal.butter(3, (lo, hi), fs=48000, btype="bandpass", output="sos")
    return signal.sosfilt(sos, x, axis=0).astype("f")


def power(x, t, start, end):
    y = x[max(0, t + start)*48:max(0, t + end)*48]
    return float(10*np.log10(1e-12 + np.mean(y*y))) if len(y) else -120.


def velocity(v):
    return int(np.clip(round(v), 1, 127))


def outliers(features):
    """Require a recurring dark, quiet cluster and a separate normal snare population."""
    if len(features) < 8:
        return set()
    body, high = np.median([f[:2] for f in features.values()], axis=0)
    candidates = {t for t, (b, h, gap) in features.items()
                  if gap > 500 and -62 < b < body-6 and h < high-18 and h-b < -24}
    return candidates if len(candidates) >= 3 and len(candidates)*2 < len(features) else set()


def plan(x, rows, reports=()):
    if x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f' or not np.isfinite(x).all():
        raise ValueError("Expected finite stereo floating point audio")
    rows = sorted(tuple(r) for r in rows)
    if any(t < 0 or t*48 >= len(x) for t, _, _ in rows):
        raise ValueError("Note outside source")
    high = band(x, 7000, 16000)
    body = band(x, 140, 400)
    mid = band(x, 1000, 4700)
    snares = {t: (power(body,t,0,120), power(high,t,0,120),
                  min((abs(t-u) for u,k,_ in rows if (u,k)!=(t,38)), default=10000))
              for t,n,_ in rows if n == 38}
    pads = outliers(snares)
    normal = [b for t,(b,_,_) in snares.items() if t not in pads and b > -65]
    reference = float(np.median(normal)) if normal else -30.
    hats = [t for t,n,_ in rows if n in HATS]
    protected = {t for t,n,_ in rows if n in CRASHES}
    weak = {r["ms"] for r in reports if not (r.get("raw") or {}).get("confident", True)
            and not (r.get("clean") or {}).get("confident", True) and r.get("decay_db", 0) < -4}
    changes, output, envelope = [], [], []
    for t,n,v in rows:
        k,w = n,v
        if t in pads and n == 38:
            changes.append((t, "preserve", n, v))
            continue
        if n == 38 and len(normal) >= 5 and v >= 80:
            diff = snares[t][0]-reference
            if snares[t][0] > -65:
                w = velocity(v+np.clip(2*diff, -14, 5))
        elif n in HATS and not any(abs(t-u)<45 for u in protected):
            isolated = not any(abs(t-u)<40 and j not in HATS for u,j,_ in rows)
            lag = min((t-u for u in snares if u<t), default=10000)
            # Avoid a second open hat from a delayed snare return. Require
            # independent evidence in both bands before vetoing the proposal.
            if (isolated and n in (24,25) and 55 <= lag <= 105 and t in weak
                    and power(high,t,0,22)-power(high,t,-20,0) < 3
                    and power(mid,t,0,22)-power(mid,t,-20,0) < 2):
                changes.append((t, "return", n, v))
                continue
            nearby = [u for u in hats if abs(t-u)<=660]
            gap = min((u-t for u in nearby if u>t), default=1000)
            if (len(nearby)>=4 and gap>=140 and isolated and n in (24,25,42)
                    and not any(t+35<u<t+min(gap,155) for u,_,_ in rows)):
                attack = power(high,t,0,40)
                decay = power(high,t,85,min(155,gap-8))-attack
                if attack > -65 and decay < -8:
                    k = 42
                    w = velocity(v + np.clip((attack+37)*1.3, -15, 5))
                    envelope.append((t, gap, decay, float(np.clip((-41-attack)*.55,0,3.5))))
        if (n,v)!=(k,w):
            changes.append((t, "snare" if n==38 else "hat", n, v, k, w))
        output.append((t,k,w))
    if len({(t,n) for t,n,_ in output}) != len(output):
        raise ValueError("Duplicate lane onset after articulation selection")
    return output, dict(changes=changes, pads=sorted(pads), envelope=envelope)


def shape_hats(hats, report):
    """Match the early decay, releasing the gain before the next stroke."""
    out = hats.copy()
    high = band(hats, 7000, 16000)
    for t, gap, target, lift in report["envelope"]:
        end = min(gap-5, 245)
        attack = power(high,t,0,40)
        decay = power(high,t,85,min(155,gap-8))-attack
        reduction = np.clip(target-decay, -16, 0)
        if attack < -85:
            continue
        chunk = out[t*48:(t+end)*48]
        gain = np.interp(np.arange(len(chunk))/48, [0,32,85,end-20,end],
                         [0,0,reduction,reduction,0])
        # Compensate for the steep low-velocity response of closed samples.
        gain += np.interp(np.arange(len(chunk))/48, [0,4,end-20,end], [0,lift,lift,0])
        chunk *= (10**(gain/20))[:,None]
    return out


def snare_voice(source, snare, events):
    """Select a bounded body/attack tilt from repeated non-kick snare hits."""
    if source.shape != snare.shape:
        raise ValueError("Misaligned stems")
    times = [t for t,n,v in events if n == 38 and v >= 80
             and not any(abs(t-u)<45 and k in {36,41,43,45,47,48,50}
                         for u,k,_ in events)]
    if len(times) < 5:
        return snare.copy(), 0.
    def balance(x):
        low = band(x, 140, 400)
        upper = band(x, 1000, 4700)
        return np.array([power(low,t,0,105)-power(upper,t,0,105) for t in times])
    delta = float(np.clip(np.median(balance(source)-balance(snare))*.6, -5, 5))
    # Complementary low/high shelves via a zero-phase crossover on the snare bus.
    crossover = signal.butter(2, 700, fs=48000, output="sos")
    low = signal.sosfiltfilt(crossover, snare, axis=0).astype("f")
    g = 10**(delta/40)
    voiced = low*g + (snare-low)/g
    # Match the low-mid transient and ring independently. Avoid estimating
    # treble tone from a source containing concurrent cymbals.
    def profile(x):
        resonance = band(x, 400, 950)
        body = band(x, 140, 400)
        return np.median([[power(resonance,t,l,r)-power(body,t,0,40)
                           for l,r in [(0,40),(70,145)]] for t in times], axis=0)
    attack, tail = np.clip(.8*(profile(source)-profile(voiced)), -6, 4)
    contour = np.zeros(len(snare), dtype="f")
    for t,n,_ in sorted(events):
        if n != 38:
            continue
        chunk = contour[t*48:(t+260)*48]
        chunk[:] = np.interp(np.arange(len(chunk))/48, [0,4,36,80,170,260],
                             [chunk[0],attack,attack,tail,tail,0])
    section = signal.butter(2, (400,950), fs=48000, btype="bandpass", output="sos")
    mids = signal.sosfiltfilt(section, voiced, axis=0).astype("f")
    voiced += mids*(10**(contour[:,None]/20)-1)
    return voiced, delta


def preserve(kit, source, report, events):
    """Crossfade only the isolated source regions, after leveling both signals."""
    if source.shape != kit.shape:
        raise ValueError("Misaligned stems")
    out = kit.copy()
    times = [t for t,_,_ in events] + list(report["pads"])
    for t in report["pads"]:
        following = min((u-t for u in times if u>t), default=1600)
        stop = min(1100, following-80)
        if stop < 240:
            raise ValueError("Source event is not isolated")
        start = max(0,t-75)*48
        region = slice(start,(t+stop)*48)
        ms = (np.arange(len(out[region]))+start)/48-t
        weight = np.interp(ms,[-75,-30,stop-120,stop],[0,1,1,0])[:,None]
        out[region] += weight*(source[region]-out[region])
    return out


def check_pair(baseline, candidate, old_mix, new_mix, ratio, tolerance=2/32768):
    """Check that the only mix difference is the drum delta at a fixed gain."""
    if not np.isfinite(ratio) or ratio <= 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid gain or tolerance")
    if baseline.ndim != 2 or baseline.shape[1] != 2 or not len(baseline):
        raise ValueError("Expected stereo")
    for x in (baseline, candidate, old_mix, new_mix):
        if x.shape != baseline.shape or x.dtype.kind != 'f' or not np.isfinite(x).all():
            raise ValueError("Non-finite or misaligned audio")
        if np.max(np.abs(x)) >= 1:
            raise ValueError("No headroom")
    residual = float(np.max(np.abs(new_mix-old_mix-ratio*(candidate-baseline))))
    if residual > tolerance:
        raise ValueError("Backing changed")
    return residual
