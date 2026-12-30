import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
from .cymbal_balance import balance
from .crash_detection import recover
from . import pipeline


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000,2),dtype='f')
        self.high = self.x.copy()
        self.high[14400:21600] = (.07*np.sin(2*np.pi*13500*np.arange(7200)/48000))[:,None]
        self.clip = np.random.default_rng(42).normal(0,.04,(24000,2)).astype('f')
        self.crash = self.x.copy()
        self.crash[14400:38400] = self.clip
        self.rows = [(300,42,99),(300,49,102)]
        self.layers = [(300,49,self.clip)]

    def test_hat_only_and_no_boost_on_quiet_hat(self):
        target = self.high*.45
        b,log = balance(target,self.high,self.high,self.rows,[])
        self.assertLess(np.linalg.norm(b-target),np.linalg.norm(self.high-target)*.2)
        self.assertEqual([r['voice'] for r in log],['brightness'])
        b,log = balance(self.high,target,target,self.rows,[])
        self.assertEqual(log,[])

    def test_mixed_hat_crash_and_unchanged_shells(self):
        snare = self.x.copy()
        snare[14400:16000] = .25
        mix = self.high+self.crash+snare
        original = mix.copy()
        target = self.high*.4+self.crash*.5+snare
        b,log = balance(target,mix,self.high,self.rows,self.layers)
        self.assertTrue(any(r['voice']=='crash' for r in log))
        self.assertLess(np.linalg.norm(b-target),np.linalg.norm(mix-target))
        np.testing.assert_array_equal(original,mix)
        np.testing.assert_array_equal(b[:14000],mix[:14000])

    def test_no_change_and_protection(self):
        mix = self.high+self.crash
        for source,pads in ((mix,[]),(self.x,[325])):
            b,log = balance(source,mix,self.high,self.rows,self.layers,pads)
            self.assertEqual(log,[])
            np.testing.assert_array_equal(b,mix)
        with self.assertRaises(ValueError):
            balance(mix,mix,self.high,self.rows,self.layers*2)

    def test_conditional_host_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'run'
            def draft(src,d):
                d.mkdir()
                wavfile.write(d/'Original-Drums.wav',48000,self.crash*.5)
            def bounce(d,e):
                return dict(cymbal_buses=dict(mix=self.crash,hats=self.x,crashes=self.layers))
            with patch.object(pipeline,'measure',return_value=(None,{})), \
                 patch.object(pipeline,'refine',return_value=(self.rows,[])):
                pipeline.run(tmp,dest,draft,lambda d:None,bounce,lambda d,e,*a:e,crash_notes=None)
            rate,b = wavfile.read(dest/'Balanced-Drums.wav')
            self.assertEqual(rate,48000)
            self.assertLess(np.linalg.norm(b),np.linalg.norm(self.crash))
            self.assertTrue((dest/'cymbal-balance.json').is_file())

    def test_masked_crash_requires_stereo_return_in_both_views(self):
        # A loud centred transient over a ringing cymbal initially reduces
        # stereo width. A later broad side return distinguishes a new hit.
        p = np.ones((160,3,3))*1e-5
        p[:,:,2] *= .08
        p[:,2] *= .45
        p[59:63,:2] *= 3
        p[59:63,2] *= .45
        p[63:78,:,:2] *= 1.65
        p[63:78,:,2] *= 1.5
        p[63:78,2,:2] *= .92
        rows,hits = recover(p,p,[(600,38,100)])
        self.assertTrue(any(r.get('masked') and r['decision']=='add' for r in hits))
        quiet = p.copy()
        quiet[63:78]=quiet[10]
        self.assertEqual(recover(p,quiet,[(600,38,100)])[0],[(600,38,100)])
