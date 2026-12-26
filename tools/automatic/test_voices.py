import unittest
import numpy as np
from .voices import estimate_choke, gestures, resonance, fit, identify, overlap_models, overlapping
from .sustain import restore


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(19200,2))*.01

    def test_silence_rejected(self):
        self.assertIsNone(identify({},self.x*0))

    def test_amplitude_invariance(self):
        bank = fit([(42,self.x),(51,self.x*np.exp(-np.arange(19200)[:,None]/1000))])
        self.assertEqual(identify(bank,self.x*.3)['note'],42)

    def test_choke_and_natural_decay(self):
        curve = np.full(360,-35.)
        curve[167:] -= 32
        self.assertLess(abs(estimate_choke(curve)-167),16)
        self.assertIsNone(estimate_choke(np.linspace(-30,-50,360)))

    def test_shell_only_null(self):
        model = overlap_models([(36,self.x),(42,self.x*.8),(51,self.x[::-1])])
        self.assertFalse(overlapping(model,self.x,36)['confident'])
        self.assertIsNone(overlapping(model,self.x,38))

    def test_flam_ghost_and_roll(self):
        rows = [(0,38,44),(23,38,116),(300,38,100),(380,38,104),(500,38,110)]
        self.assertCountEqual([e['kind'] for e in gestures(rows)],['flam','ghost','roll'])

    def test_simultaneous_shell_is_not_flam(self):
        self.assertEqual(gestures([(20,38,110),(23,36,98),(23,49,115)]),[])

    def test_resonance(self):
        # Nonmusical impulse response with a known resonant frequency.
        a = np.sin(np.arange(19200)*2*np.pi*116/48000)
        self.assertEqual(resonance(np.stack([a,a],axis=1))[0],116)

    def test_sustain_preserves_matching_control(self):
        out,report = restore(self.x,self.x,self.x,[(0,49,98)],{49:self.x},[])
        self.assertEqual(report,[])
        np.testing.assert_array_equal(out,self.x)

    def test_tail_and_choke(self):
        kit = self.x.copy()
        kit[6000:] *= .05
        args = (kit,self.x,self.x,[(0,49,100)],{49:self.x})
        out,report = restore(*args,[])
        self.assertTrue(report)
        np.testing.assert_array_equal(out[:2000],kit[:2000])
        self.assertGreater(np.std(out[9000:14000]),np.std(kit[9000:14000]))
        self.assertFalse(restore(*args,[dict(ms=0,choke_ms=125)])[1])
