import unittest
import tempfile
from pathlib import Path
import numpy as np
from .cymbal_pulse import plan,update,runs,shape,bands,measure,review
from .pipeline import rhythmic_cymbals


class Pulse(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0,.0001,(150000,2))
        self.rows = []
        self.labels = {42:'closed hat',49:'crash'}
        self.times = [500,1000,1500,2000,2500]
        for t in self.times:
            self.x[t*48:(t+200)*48] *= 100
            self.rows.extend([(t,36,110),(t,42,90)])
            if t<=1500:
                self.rows.append((t,49,100))
        self.rows.append((1750,42,65))
        self.zero = self.x*0

    def test_tempo(self):
        for interval in (221,450,765,1030):
            ticks = tuple(i*interval for i in range(6))
            self.assertEqual(list(runs(ticks)),[ticks])

    def test_no_invented_strike(self):
        self.assertFalse(list(runs([500,1000,2000,2500])))

    def test_layers(self):
        groups = plan(self.x,self.rows,self.labels)
        rows = update(self.rows,groups)
        self.assertEqual([t for t,n,v in rows if n==49],self.times)
        self.assertEqual([t for t,n,v in rows if n==36],self.times)
        self.assertNotIn((1750,42,65),rows)

    def test_protect(self):
        self.assertFalse(plan(self.x,self.rows,self.labels,[1500]))

    def test_no_anchor(self):
        rows = [r for r in self.rows if r[1]!=49]
        self.assertEqual(update(rows,plan(self.x,rows,self.labels)),sorted(rows))

    def test_shape(self):
        a = self.x.copy()
        for t in self.times:
            a[t*48:(t+50)*48] *= .6
            a[(t-70)*48:(t-18)*48] *= 2
        y = shape(self.x,a,self.zero,self.times)
        ref = measure(bands(self.x),self.times)
        self.assertLess(abs(measure(bands(y),self.times)-ref).mean(),
                        abs(measure(bands(a),self.times)-ref).mean())
        np.testing.assert_allclose(y[72000+9600:72000+12000],a[72000+9600:72000+12000])

    def test_veto(self):
        y,rows,log = review(self.x,self.x,self.zero,self.zero,self.rows,plan(self.x,self.rows,self.labels))
        self.assertEqual(rows,sorted(self.rows))
        np.testing.assert_array_equal(y,self.x)

    def test_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = rhythmic_cymbals(out,self.x,self.x,self.zero,[],{},None)
            self.assertEqual(rows,[])
            self.assertTrue((out/'audit.json').exists())

    def test_intermediate_kick(self):
        self.rows.append((1750,36,95))
        self.x[1750*48:1760*48] *= 3
        self.x[1760*48:1810*48] *= .1
        rows = update(self.rows,plan(self.x,self.rows,self.labels))
        self.assertIn((1750,36,95),rows)
        self.assertNotIn((1750,42,65),rows)

    def test_intermediate_attack(self):
        self.x[1750*48:1840*48] *= 100
        rows = update(self.rows,plan(self.x,self.rows,self.labels))
        self.assertIn((1750,42,65),rows)
