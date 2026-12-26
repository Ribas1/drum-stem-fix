"""Stereo cymbal recovery independent of drum shell detection."""
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile


def energy(x):
    out = []
    for lo,hi in [(2300,5100),(5400,9300),(9600,15100)]:
        filt = signal.butter(3,(lo,hi),btype='bandpass',fs=48000,output='sos')
        a = signal.sosfiltfilt(filt,x,axis=0)
        for y in [a.mean(axis=1),.5*(a[:,0]-a[:,1])]:
            out.append((y[:len(y)//96*96].reshape(-1,96)**2).mean(1))
    return np.array(out).T


def stats(x):
    def dbp(a):
        return 10*np.log10(a.clip(1e-12))
    def smooth(a,w):
        return ndimage.uniform_filter1d(a,w,axis=0,mode='nearest')
    q = smooth(x,6)
    high = .48*(q[:,2]+q[:,3])+.52*(q[:,4]+q[:,5])
    side = .5*(q[:,3]+q[:,5])
    m,s,l = dbp(high),dbp(side),dbp(q[:,0])
    def rise(a):
        return a-np.roll(dbp(smooth(10**(a/10),20)),14)
    d,sd,ld = rise(m),rise(s),rise(l)
    onset = d.clip(0,14)+.26*sd.clip(0,9)-.23*ld.clip(0,15)
    for i in signal.find_peaks(onset,distance=36,height=2.3,prominence=1.6)[0]:
        if i<60 or i+120>=len(x):
            continue
        yield (int(i*2-6),m[i],s[i],onset[i],dbp(high[i+18:i+72].mean()),
               dbp(side[i+18:i+72].mean()),l[i],d[i])


def recover(path, rows):
    rate,x = wavfile.read(path)
    if rate!=48000 or x.ndim!=2 or x.shape[1]!=2 or x.dtype!=np.int16:
        raise ValueError('Expected stereo 48 kHz PCM16')
    shells = [r for r in rows if r[1] in (35,36,37,38,40,41,43,45,47,48,50)]
    sn = [t for t,k,v in shells if k==38]
    cym = [r for r in rows if r[1] not in {35,36,37,38,40,41,43,45,47,48,50}]
    used,accepted = set(),[]
    for a,m,s,rise,sus,width,body,d in stats(energy(x.astype('f')/32768)):
        if width < -48.6 or sus < -42.1 or m < -42 or rise < 2.85:
            continue
        if (s < -54 and body>-32 and width < -46) or (d<1.6 and width < -44):
            continue
        u = min(sn,key=lambda t:abs(t-a),default=a)
        t = u if -12<=a-u<=62 else a
        near = [j for j,(b,k,v) in enumerate(cym) if abs(b-t)<64]
        if near:
            t = cym[near[0]][0]
        if accepted and t-accepted[-1][0]<84:
            continue
        if any(cym[j][1] not in (21,42) for j in near):
            continue
        crash = (width>-42.5 and sus>-36.5 and rise>3.5 and s>-48
                 and not any(k==49 and t-u<640 for u,k,v in accepted))
        if not crash and near and width<-46:
            continue
        k = 49 if crash else 25 if width>-45 and sus>-39.3 else 24
        v = int(np.clip(round(88+2.7*(sus+40)+1.2*(width+46)+min(5,rise)),72,116))
        if not crash:
            used.update(near)
        accepted.append((t,k,v))
    keep = [(t,42 if k==21 else k,v) for j,(t,k,v) in enumerate(cym) if j not in used]
    return sorted(shells+keep+accepted),accepted
