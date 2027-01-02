"""Source-guided, post-render refinement of aligned 48 kHz stereo drum buses."""
import numpy as np
from scipy.optimize import nnls
from scipy.signal import stft, istft
from . import timbre as tm
from .cymbal_context import SHELL
from .recovery import validate

PHASES = ((0, 40), (42, 100), (104, 182))
TOMS = {41, 43, 45, 47, 48, 50}
LOW = (35, 55, 75, 96, 123, 155, 190, 245, 320, 420, 600, 900, 1400, 2200, 3100)
PRE, POST = 30, 210


def powers(y, times, bands):
    return 10 ** (tm.fingerprint(y, times, bands, PHASES) / 10)


def template_bank(samples):
    """Median multivelocity templates, normalized separately in each phase."""
    bank = {}
    for note, takes in samples.items():
        p = np.stack([powers(y, [0], LOW)[0].sum(1) for y in takes])
        if np.max(p) < 1e-10:
            continue
        bank[note] = np.median(p / np.maximum(p.sum(-1, keepdims=True), 1e-12), axis=0)
    return bank


def ownership(power, note, others, bank):
    """Estimate tom share by a nonnegative fit against competing kit voices."""
    names = [note] + sorted(set(others) - {note})
    if any(n not in bank for n in names):
        return np.zeros_like(power)
    result = []
    for i, p in enumerate(power):
        basis = np.stack([bank[n][i] for n in names], 1)
        # Work in amplitude to avoid the kick fundamental dominating the fit.
        basis = np.sqrt(basis)
        weights, _ = nnls(basis, np.sqrt(p))
        energy = (basis * weights) ** 2
        share = energy[:, 0] / (energy.sum(1) + 1e-14)
        result.append(share * np.minimum(1, energy[:, 0] / (p + 1e-14)))
    return np.array(result)


def modify(y, gain, bands, end):
    """Return only the bounded delta, with a smooth fade before the next hit."""
    metal = bands == tm.METAL
    centres = np.sqrt(np.array(bands[1:]) * bands[:-1])
    knots = [0, *centres, 18500 if metal else 3150, 24000]
    n = 1024 if metal else 2048
    out = []
    for ch, x in enumerate((y @ tm.MS).T):
        f, sec, z = stft(x, 48000, nperseg=n, noverlap=3*n//4)
        ms = sec * 1000 - PRE
        weights = np.array([np.interp(ms, [20, 71, 143], unit) for unit in np.eye(3)])
        curves = np.array([np.interp(f, knots, [0, *row, 0, 0]) for row in gain[:, ch]])
        db = curves.T @ weights
        if metal:
            db *= np.interp(f, [0, 3050, 3650, 24000], [0, 0, 1, 1])[:, None]
        out.append(istft(z * np.expm1(db * np.log(10)/20), 48000,
                         nperseg=n, noverlap=3*n//4)[1][:len(x)])
    fade = np.interp(np.arange(len(y))/48-PRE, [-18, 0, end-23, end], [0, 1, 1, 0])
    return (np.stack(out, 1) @ (2*tm.MS)) * fade[:, None]


def tom_guard(source, previous, trial, start, times):
    """Check all intersecting tom windows, including tails under the next hit."""
    for t in times:
        a, b = (t-start)*48, (t-start+200)*48
        if a<0 or b>len(previous):
            continue
        def signature(x):
            fp = tm.fingerprint(x[a:b], [0], tm.TOM, ((2,54),(76,160),(162,200)))
            tone = tm.features(fp)[0][0]
            levels = 10*np.log10((10**(fp[0]/10)).sum((1,2)))
            return tone,np.diff(levels)
        ref, env = signature(source)
        old, before = signature(previous)
        new, after = signature(trial)
        change = abs(new-ref).mean(1)-abs(old-ref).mean(1)
        decay = abs(after-env).mean()-abs(before-env).mean()
        if .8*change.mean()+.2*decay>.0001 or change[-1]>.01:
            return False
    return True


def refine(source, previous, shell, rows, labels, bank, protected=(),capture=None):
    """Return a new mix and decisions. Input performance and audio are immutable."""
    validate(source, rows)
    for y in (previous, shell):
        validate(y, [])
        if y.shape != source.shape:
            raise ValueError('Unaligned audio')
    if any(a < 0 or a > b for a,b in protected):
        raise ValueError('Invalid protected interval')
    out = previous.copy()
    decisions = []
    tom_times = sorted({t for t,n,_ in rows if n in TOMS})
    for metal in (False, True):
        bus = previous-shell if metal else shell
        bands = tm.METAL if metal else LOW
        events = sorted((t,n) for t,n,_ in rows if (n not in SHELL)==metal)
        times = sorted({t for t,n in events if t>=PRE and (t+POST)*48<=len(bus)
                        and not any(t-PRE<=b and t+POST>a for a,b in protected)})
        if not times:
            continue
        ref, old, layer = [powers(y, times, bands) for y in (source, previous, bus)]
        other = powers(previous-bus, times, bands)
        for i,t in enumerate(times):
            voices = [n for u,n in events if u==t]
            note = next((n for n in voices if n in TOMS), voices[0])
            group = labels.get(note) if metal else {36:'kick',38:'snare'}.get(note)
            if note in TOMS:
                group = 'tom'
            if not group or (not metal and note not in TOMS and len(voices)>1):
                continue
            near = [(u,n) for u,n in events if -80<u-t<182 and (u,n)!=(t,note)]
            if not metal and note not in TOMS and any(n in TOMS and abs(t-u)<90 for u,n in near):
                continue
            end = min([POST]+[u-t-18 for u,n in events if u>t+30])
            if end<50:
                continue
            a,b,p,q = ref[i],old[i],layer[i],other[i]
            if not metal:
                a,b,p,q = [x.sum(1,keepdims=True) for x in (a,b,p,q)]
            share = p/(p+q+1e-14)
            if note in TOMS:
                competitors = [n for u,n in near if abs(t-u)<85]
                mask = np.minimum(ownership(a[:,0],note,competitors,bank),
                                  ownership(p[:,0],note,competitors,bank))
                if mask.mean()<.12:
                    continue
                share *= mask[:,None,:]
            delta = 10*np.log10(a/b)
            # Retain most of the played accent while following changes in colour.
            delta -= .65*np.median(delta,axis=(1,2),keepdims=True)
            gain = share*np.clip(.55*delta,-3,3)
            if not metal:
                gain = np.repeat(gain,2,axis=1)
            s = slice((t-PRE)*48,(t+POST)*48)
            trial = out[s]+modify(bus[s],gain,bands,end)
            if not metal:
                # Bound loudness drift with a smooth adjustment on the edited bus.
                ratio = np.linalg.norm(trial)/(np.linalg.norm(out[s])+1e-12)
                if ratio>1.045 or ratio<.956:
                    fraction = min(1.,.045/abs(ratio-1))
                    trial = out[s]+fraction*(trial-out[s])
            if abs(trial).max()>=.999:
                continue
            def metric(y):
                return tm.fingerprint(y,[PRE],bands,tm.SHORT)
            target = metric(source[s])
            before, after = [float(tm.error(target,metric(y),metal)[0]) for y in (out[s],trial)]
            if after+.025>=before:
                continue
            if note in TOMS:
                # A nearby kick or snare must not pay for the tom improvement.
                bad = False
                for u,n in near:
                    if n not in (36,38):
                        continue
                    lo,hi = max(t-PRE,u),min(t+POST,u+144)
                    if hi-lo<45:
                        continue
                    def neighbour(y):
                        return tm.fingerprint(y,[lo-t+PRE],tm.KICK if n==36 else tm.SNARE,
                                              ((0,hi-lo),))
                    def distance(y):
                        return np.mean(abs(neighbour(y)-neighbour(source[s])))
                    if distance(trial)>distance(out[s])+.01:
                        bad=True
                if bad:
                    continue
            affected = [u for u in tom_times if t-218<u<t+end]
            if affected:
                lo = min(affected[0],t-PRE)
                hi = max(affected[-1]+200,t+POST)
                region = slice(lo*48,hi*48)
                test = out[region].copy()
                offset = (t-PRE-lo)*48
                test[offset:offset+len(trial)] = trial
                if not tom_guard(source[region],out[region],test,lo,affected):
                    continue
            if capture is not None: capture(group,s,trial-out[s])
            out[s] = trial
            decisions.append(dict(time=t, note=note, family=group, overlap=bool(near),
                                  before=before, after=after))
    return out, decisions
