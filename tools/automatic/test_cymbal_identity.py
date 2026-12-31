import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfilt
from .cymbal_identity import select, decide, signature, profile
from .pipeline import identify_cymbals


class Identity(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(28).normal(0,.02,(9600,2))
        self.hat = noise*np.exp(-np.arange(9600)[:,None]/6000)
        ride = sosfilt(butter(4,4800,fs=48000,output='sos'),self.hat,axis=0)
        self.bank = {(42,90):('closed hat',None,self.hat),(51,90):('ride',None,ride)}
        self.rows = [(400,42,90),(800,36,95),(800,51,90),(1200,42,90)]
        self.zero = np.zeros((96000,2))
        self.ref = self.zero.copy()
        for t in (400,800,1200):
            self.ref[t*48:t*48+9600] = self.hat
        self.base = self.ref.copy()
        self.base[38400:48000] = ride

    def suggestions(self,protected=()):
        return select(self.ref,self.base,self.zero,self.rows,self.bank,protected)

    def test_gain_invariance(self):
        np.testing.assert_allclose(signature(profile(self.hat)),
                                   signature(profile(self.hat*.4)),atol=.001)
        self.assertFalse(select(self.ref,self.ref*.4,self.zero,self.rows,self.bank))

    def test_context(self):
        edits = self.suggestions()
        self.assertEqual(len(edits),1)
        self.assertEqual(edits[0]['new'],(800,42,90))
        self.assertEqual(edits[0]['peers'],2)
        audio,rows,log = decide(self.ref,self.base,self.zero,self.rows,edits,self.ref,self.bank)
        self.assertTrue(log[0]['accepted'])
        self.assertIn((800,36,95),rows)
        np.testing.assert_allclose(audio,self.ref)

    def test_abstain_without_support(self):
        edits = self.suggestions()
        edits[0].update(support=0,peers=0)
        audio,rows,_ = decide(self.ref,self.base,self.zero,self.rows,edits,self.ref,self.bank)
        self.assertEqual(rows,self.rows)
        np.testing.assert_array_equal(audio,self.base)

    def test_protected(self):
        self.assertFalse(self.suggestions([800]))

    def test_previous_cannot_switch_class(self):
        history = [dict(self.suggestions()[0],accepted=True,kind='voice')]
        _,rows,_ = decide(self.ref,self.base,self.zero,self.rows,[],self.base,self.bank,
                          (self.ref,history))
        self.assertEqual(rows,self.rows)

    def test_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = identify_cymbals(out,self.ref,self.ref,self.zero,self.rows,self.bank,
                                     lambda _: self.fail('unexpected render'))
            self.assertEqual(rows,self.rows)
            self.assertTrue((out/'audit.json').exists())

    def test_silent_kit_cannot_copy_source(self):
        from .cymbal_identity import finish_hit
        sl = slice(32000,54080)
        y = finish_hit(self.ref[sl],self.zero[sl],self.zero[sl])
        np.testing.assert_array_equal(y,self.zero[sl])

    def test_previous_obeys_protection(self):
        history = [dict(self.suggestions()[0],accepted=True,kind='voice')]
        bank = dict(self.bank)
        bank[51,90] = ('closed hat',None,self.hat)
        _,rows,_ = decide(self.ref,self.base,self.zero,self.rows,[],self.base,bank,
                          (self.ref,history),[800])
        self.assertEqual(rows,self.rows)

    def test_short_bank(self):
        with self.assertRaises(ValueError):
            select(self.ref,self.base,self.zero,self.rows,
                   {(42,90):('closed hat',None,self.hat[:4800])})
