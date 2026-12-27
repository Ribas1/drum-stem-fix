import unittest
import numpy as np
from .leakage import attacks, scan, isolated_gaps


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000*4,2),dtype='f')
        self.rng = np.random.default_rng(42)
        self.x[48000:48960] = self.rng.normal(0,.1,(960,2))
        self.times = attacks(self.x)

    def test_one_candidate_despite_multiple_peaks(self):
        hits = scan(self.x,self.x*.3,self.times)
        self.assertEqual(len(hits),1)
        self.assertGreater(hits[0]['wave'],.999)
        pads = [100,2200,3200]
        self.assertEqual(isolated_gaps(self.x,hits+hits,pads,[]),[hits[0]['ms']])
        self.assertFalse(isolated_gaps(self.x,hits,pads,[(1005,38,100)]))
        self.assertFalse(isolated_gaps(self.x,hits,pads[:2],[]))
        self.assertFalse(isolated_gaps(self.x,hits,[1100,2200,3200],[]))

    def test_independent_simultaneous_stroke(self):
        y = self.x.copy()
        y[48000:48960] = self.rng.normal(0,.1,(960,2))
        self.assertFalse(scan(self.x,y,self.times))

    def test_shifted_or_silent(self):
        for shift in (-137,137):
            self.assertFalse(scan(self.x,self.x,self.times,shift))
        self.assertFalse(scan(self.x,self.x*0,self.times))
        self.assertFalse(scan(self.x,-self.x,self.times))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            scan(self.x,self.x[1:],self.times)
        y = self.x.copy()
        y[0,0] = np.nan
        with self.assertRaises(ValueError):
            scan(self.x,y,self.times)
