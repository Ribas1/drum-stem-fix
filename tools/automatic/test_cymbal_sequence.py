import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfilt
from .cymbal_sequence import plan,review
from .pipeline import sequence_cymbals


class Sequence(unittest.TestCase):
    def setUp(self):
        hit = np.random.default_rng(29).normal(0,.01,(9600,2))
        self.bank = {(51,90):('ride',None,hit),(59,90):('ride',None,hit)}
        self.rows = [(400,59,90),(800,36,110),(800,51,90),(1200,59,90)]
        self.zero = np.zeros((96000,2))
        self.ref = self.zero.copy()
        for t in (400,800,1200):
            self.ref[t*48:t*48+9600] = hit
        self.base = self.ref.copy()
        self.base[38400:48000] = sosfilt(butter(4,5000,fs=48000,output='sos'),hit,axis=0)

    def edits(self):
        return plan(self.ref,self.base,self.zero,self.rows,self.bank)

    def test_recurring_ride(self):
        edits = self.edits()
        self.assertEqual(edits[0]['new'],(800,59,90))
        audio,rows,log = review(self.ref,self.base,self.zero,self.ref,self.rows,edits)
        self.assertIn((800,36,110),rows)
        self.assertIn((800,59,90),rows)
        np.testing.assert_array_equal(audio[:38160],self.base[:38160])
        np.testing.assert_array_equal(audio[57360:],self.base[57360:])

    def test_no_gain_only_vote(self):
        self.assertFalse(plan(self.ref,self.ref*.6,self.zero,self.rows,self.bank))

    def test_no_cross_family(self):
        self.bank[59,90] = ('crash',None,None)
        self.assertEqual(self.edits()[0]['new'],(800,51,90))

    def test_protect(self):
        self.assertFalse(plan(self.ref,self.base,self.zero,self.rows,self.bank,[800]))

    def test_different_decay(self):
        self.ref[38400:48000] *= np.exp(-np.arange(9600)[:,None]/2500)
        self.assertEqual(self.edits()[0]['new'],(800,51,90))

    def test_no_swap_for_identical_render(self):
        _,rows,_ = review(self.ref,self.base,self.zero,self.base,self.rows,self.edits())
        self.assertEqual(rows,self.rows)

    def test_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = sequence_cymbals(out,self.ref,self.ref,self.zero,self.rows,self.bank,
                                    lambda _: self.fail('unexpected bounce'))
            self.assertEqual(rows,self.rows)
            self.assertTrue((out/'Matched.wav').exists())
