import unittest
import numpy as np
from .tom_spill import filter_toms


class Spill(unittest.TestCase):
    def test_isolated_shared_and_overlapping(self):
        rng = np.random.default_rng(42)
        y = rng.normal(0,.05,48000)
        side = np.column_stack((y,-y))
        rows = [[380,47,105],[380,42,99]]
        for x,back,expected in [(side,side*.5,rows[1:]),
                                 (side,np.roll(side,600,axis=0),rows),
                                 (side,side*0,rows),
                                 (side+y[:,None]*2,side,rows)]:
            out,log = filter_toms(x,back,rows)
            self.assertEqual(out,expected)
            self.assertEqual(len(log),1)

    def test_independent_attack(self):
        rng = np.random.default_rng(7)
        y = rng.normal(0,.07,48000)
        backing = np.column_stack((y,-y))
        x = backing.copy()
        x[200*48:230*48] += rng.normal(0,.16,(30*48,1))
        rows = [[200,45,95]]
        self.assertEqual(filter_toms(x,backing,rows)[0],rows)
        with self.assertRaises(ValueError):
            filter_toms(x,backing[1:],rows)

    def test_quiet_tom_over_shared_signal_is_review_only(self):
        rng = np.random.default_rng(42)
        side = rng.normal(0,.05,48000)
        bed = np.column_stack((side,-side))
        x = bed.copy()
        t = np.arange(6000)/48000
        x[9600:15600] += (.04*np.sin(2*np.pi*150*t)*np.exp(-t/.06))[:,None]
        rows = [[200,47,63]]
        out,log = filter_toms(x,bed,rows)
        self.assertEqual(out,rows)
        self.assertEqual(log[0]['action'],'review')

    def test_missing_backing_and_roll_log(self):
        from .tom_spill import apply
        y = np.random.default_rng(10).normal(0,.03,48000)
        x = np.column_stack((y,-y))
        rows = [[120,47,110],[120,42,99]]
        additions = [dict(ms=120,note=47)]
        self.assertEqual(apply(x,None,rows,additions),(rows,additions,[]))
        out,rolls,report = apply(x,x*.3,rows,additions)
        self.assertEqual(out,rows[1:])
        self.assertEqual(rolls,[])
        self.assertEqual(report[0]['action'],'omit')
