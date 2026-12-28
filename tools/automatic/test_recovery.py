import unittest
import numpy as np
from .recovery import refine, timing_review, similarity, pitch


def blank():
    return np.zeros((48000*4,2),dtype='f')


def strike(x,t,hz,gain=.3,end=None,duration=110):
    seconds = np.arange(duration*48)/48000
    slope = ((end or hz)-hz)*1000/duration
    pulse = np.sin(2*np.pi*(hz*seconds+.5*slope*seconds**2))
    x[t*48:t*48+len(pulse)] += (gain*pulse*np.exp(-seconds*90/duration))[:,None]


def groove():
    x = blank()
    notes = []
    for t in range(150,3150,200):
        strike(x,t,60)
        if t not in (150,350,550):
            strike(x,t,220)
        notes.append((t,36,90))
        if t not in (150,350,550,1550):
            notes.append((t,38,103))
    return x,notes


class Recovery(unittest.TestCase):
    def test_silence_boundaries_and_no_input_mutation(self):
        x = blank()
        e = [(3999,38,1),(0,36,127)]
        self.assertEqual(refine(x,e),(sorted(e),[]))
        self.assertEqual(e[0][0],3999)
        self.assertFalse(x.any())
        self.assertEqual(similarity(x[:,0],0,0),0)
        self.assertEqual(pitch(x[:,0],3999)[0],0)

    def test_reject_invalid(self):
        x = blank()
        for row in [(-1,36,90),(4000,42,63),(100,38,0),(1.2,38,90),(1,128,95)]:
            with self.assertRaises(ValueError):
                refine(x,[row])
        with self.assertRaises(ValueError):
            refine(x,[(1,38,90)]*2)
        with self.assertRaises(ValueError):
            refine(x,[],clean=x[:-1])
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            refine(x,[])

    def test_simultaneous_snare_and_gain(self):
        x,e = groove()
        for gain in (1,.25):
            result,log = refine(x*gain,e)
            self.assertIn((1550,38,103),result)
            self.assertEqual([r['reason'] for r in log],['concurrent snare'])
            self.assertEqual(refine(x*gain,result)[0],result)

    def test_real_kick_without_snare(self):
        x,e = groove()
        x[1550*48:1670*48] = 0
        strike(x,1550,60)
        self.assertEqual(refine(x,e)[0],sorted(e))

    def test_no_interpolation_through_preserved_trigger(self):
        x,e = groove()
        self.assertEqual(refine(x,e,preserved=[1550])[0],sorted(e))

    def test_tom_coincidence_requires_weak_bass(self):
        x,e = groove()
        e.extend([(3300,36,100),(3300,47,105),(3600,36,100),(3600,47,105)])
        strike(x,3300,200)
        strike(x,3600,200)
        strike(x,3600,60)
        after,_ = refine(x,e)
        self.assertNotIn((3300,36,100),after)
        self.assertIn((3600,36,100),after)
        self.assertIn((3300,47,105),after)

    def test_falling_pitch_and_short_negative(self):
        x,e = groove()
        e.append((3400,38,105))
        strike(x,3400,143,end=108,duration=300)
        after,_ = refine(x,e)
        self.assertIn((3400,47,105),after)
        x[3500*48:] = 0
        self.assertIn((3400,38,105),refine(x,e,dynamics=False)[0])

    def test_repeated_click_and_stereo_control(self):
        x = blank()
        e = []
        for t in range(200,3400,250):
            strike(x,t,60)
            strike(x,t,9000,duration=23)
            e.extend([(t,36,98),(t,46,99)])
        after,_ = refine(x,e)
        self.assertTrue(all(n!=46 for _,n,_ in after))
        self.assertEqual(sum(n==42 for _,n,_ in after),len(e)//2)
        x[:,1] *= .35
        self.assertEqual(refine(x,e)[0],sorted(e))

    def test_dynamics_preserve_original_times_and_bounds(self):
        x = blank()
        e = []
        for t in range(200,3300,250):
            strike(x,t,60,.13 if t==700 else .3)
            e.append((t,36,110))
        result,_ = refine(x,e)
        self.assertEqual(refine(x,e,dynamics=False)[0],e)
        self.assertEqual([r[:2] for r in result],[r[:2] for r in e])
        self.assertTrue(94<=result[2][2]<110)

    def test_rare_burst_is_advisory(self):
        e = []
        for t in range(1000,9000,2000):
            e.append((t,38,103))
            e.extend((t-d,36,100) for d in [800,500,240])
        extra = [(2840,36,94),(2920,36,98)]
        self.assertEqual(timing_review(e),[])
        result = timing_review(e+extra)
        self.assertEqual(result,[dict(anchor=3000,kicks=[2760,2840,2920],references=[1000,5000,7000])])
        self.assertEqual(timing_review(e+extra+[(4840,36,90),(4920,36,95)]),[])


class Adapter(unittest.TestCase):
    def test_roundtrip_and_existing_take_protection(self):
        import json
        from pathlib import Path
        import tempfile
        from scipy.io import wavfile
        from .recover_performance import recover
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)/'src.wav'
            dest = Path(folder)/'take'
            x,e = groove()
            wavfile.write(src,44100,x)
            with self.assertRaises(ValueError):
                recover(src,e,dest)
            self.assertFalse(dest.exists())
            wavfile.write(src,48000,(x*32768).astype('int16'))
            result = recover(src,e,dest,clean=src)
            self.assertIn((1550,38,103),result)
            self.assertEqual(json.loads((dest/'events.json').read_text()),list(map(list,result)))
            self.assertEqual(json.loads((dest/'timing-review.json').read_text()),[])
            self.assertEqual(json.loads((dest/'decisions.json').read_text())[0]['ms'],1550)
            with self.assertRaises(FileExistsError):
                recover(src,[],dest)

    def test_articulation_pair_review(self):
        from .recovery import cymbal_review
        events = [(100,42,99),(101,49,112),(170,24,90),(300,42,99)]
        self.assertEqual(cymbal_review(events),[dict(first=(101,49),second=(170,24),interval_ms=69)])

    def test_tom_review_requires_local_contrast(self):
        from .recovery import tom_review
        x = blank()
        e = []
        for t in range(150,3550,210):
            strike(x,t,60,duration=65)
            e.append((t,36,105))
        self.assertEqual(tom_review(x,e),[])
        e.append((2250,47,105))
        self.assertEqual([r['ms'] for r in tom_review(x,e)],[2250])
        strike(x,2250,150,end=114,duration=190)
        self.assertFalse(tom_review(x,e))

    def test_isolated_second_tom_requires_two_views(self):
        x,e = groove()
        x = np.pad(x,((0,48000),(0,0)))
        e.append((3400,38,105))
        strike(x,3400,143,end=108,duration=300)
        clean = x.copy()
        strike(x,3820,125,end=91,duration=300)
        strike(x,3820,550,duration=15)
        strike(x,3820,7200,duration=20)
        self.assertFalse(any(n==45 for t,n,v in refine(x,e,clean=clean)[0]))
        result,log = refine(x,e,clean=x)
        self.assertTrue(any(3810<=t<=3840 and n==45 for t,n,v in result))
