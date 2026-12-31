from pathlib import Path
import tempfile
import unittest
import numpy as np
from .cymbal_continuity import evidence,neighbors,infer,regression,revise
from .pipeline import continuity


class Continuity(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(500,4000,500)
        self.rows = [(int(t),49 if i<6 else 42,90) for i,t in enumerate(self.times)]
        self.source = np.random.default_rng(31).normal(0,.0001,(192000,2))
        for t in self.times:
            self.source[t*48:t*48+8640] *= 100
        self.shell = self.source*0
        self.labels = {49:'crash',42:'open hat'}

    def test_extend(self):
        r = infer(self.source,self.shell,self.rows,self.labels)
        self.assertEqual(r[-1]['new'],(3500,49,90))
        self.assertEqual(revise(self.rows,r)[-1],(3500,49,90))

    def test_protect(self):
        r = infer(self.source,self.shell,self.rows,self.labels,[3500])
        self.assertIsNone(r[-1]['new'])

    def test_low_support(self):
        r = infer(self.source,self.shell,self.rows[-2:],self.labels)
        self.assertFalse(any(q['new'] for q in r))

    def test_leave_out(self):
        _,p = evidence(np.zeros((3,4)),['a','b','a'],np.array([100,300,450]))
        np.testing.assert_allclose(p,.5)

    def test_timing(self):
        for step in (205,411,765):
            times = np.arange(6)*step
            self.assertEqual(neighbors(times,5),[4,3,2,1,0])

    def test_regression(self):
        cases = [dict(name='accent',start=450,end=750)]
        self.assertFalse(regression(self.source,self.source,self.shell,cases)[0]['passed'])
        self.assertTrue(regression(self.source,self.source,self.source,cases)[0]['passed'])

    def test_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = continuity(out,self.source,self.source,self.shell,[],self.labels,None)
            self.assertEqual(rows,[])
            self.assertTrue((out/'regressions.json').exists())
