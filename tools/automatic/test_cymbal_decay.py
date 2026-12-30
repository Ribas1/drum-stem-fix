import tempfile
from pathlib import Path
import unittest
import numpy as np
from .cymbal_decay import profile,openness,propose,assess,retain
from .pipeline import refine_decay


class Decay(unittest.TestCase):
    def setUp(self):
        y = np.random.default_rng(42).normal(size=(19200,2))*.04
        self.bank = {}
        for n,tau,f in [(42,1600,'closed hat'),(24,4800,'partial hat'),(46,12500,'open hat')]:
            hit = y*np.exp(-np.arange(len(y))[:,None]/tau)
            self.bank[n,96] = (f,None,hit)
        self.rows = [(100,46,96)]
        self.source = self.render([(100,42,96)])
        self.base = self.render(self.rows)

    def render(self,rows):
        _,n,v = rows[0]
        return np.pad(self.bank[n,v][2],((4800,4800),(0,0)))

    def test_order(self):
        a,b,c = [openness(profile(x)) for _,_,x in self.bank.values()]
        self.assertLess(a,b)
        self.assertLess(b,c)

    def test_protect(self):
        for rows,protected in [(self.rows,[120]),(self.rows+[(100,42,96)],[])]:
            new,log = propose(self.source,self.base,rows,self.bank,protected=protected)
            self.assertEqual(new,sorted(rows))
            self.assertFalse(log)

    def test_hold(self):
        _,edits = propose(self.source,self.base,self.rows,self.bank)
        self.assertTrue(edits)
        checks = assess(self.source,self.base,self.base,edits)
        self.assertEqual(retain(self.rows,checks),self.rows)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'test'
            rows = refine_decay(out,self.source,self.base,self.rows,self.bank,self.render)
            self.assertEqual(rows,[(100,42,96)])
            self.assertTrue((out/'review.json').exists())

    def test_bad_alignment(self):
        with self.assertRaises(ValueError):
            propose(self.source,self.base[:-1],self.rows,self.bank)
