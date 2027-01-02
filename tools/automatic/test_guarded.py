import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import guardrails as qa, guarded_pipeline as gp, kit_decomposition as kd
from . import performance_trial as tr, verification
from .wash_benchmark import _sample


class Checks(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((48000,2),dtype='f')

    def test_change_outside(self):
        y=self.x.copy()
        y[-1]=.1
        with self.assertRaises(ValueError):
            qa.verify(self.x,y,[],[],[(0,100)])
        qa.verify(self.x,y,[],[],[(47000,48000)])

    def test_pattern_drift(self):
        with self.assertRaises(ValueError):
            qa.verify(self.x,self.x,[[50,36,90]],[[51,36,90]],[])

    def test_silence(self):
        with TemporaryDirectory() as d:
            y,ok=gp.run(Path(d)/'pass',self.x,self.x,self.x,[])
            self.assertTrue(ok)
            self.assertTrue(np.array_equal(y,self.x))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            qa.regressions({'a':0},{'a':np.nan})
        with self.assertRaises(ValueError):
            qa.regressions({'a':0},{})
        with self.assertRaises(ValueError):
            verification.compare(self.x,self.x,self.x,[],[('b',900,2000)])

    def test_local_gate(self):
        y=self.x.copy()
        y[4800:4900]=.6
        check=verification.compare(self.x,self.x,y,[],[('a',90,250),('b',600,950)])
        self.assertIn('bands',check[1]['worse'])
        self.assertFalse(check[2]['worse'])

    def test_layer_latency(self):
        self.x[960:]=.1
        self.assertEqual(tr.attack(self.x),20)
        self.assertEqual(tr.calibrate({36:{100:self.x}})[36][100][0],20)

    def test_separate(self):
        a=np.zeros((48000*6,2),dtype='f')
        rows=[]
        rng=np.random.default_rng(59)
        for t in (320,1130,2170,3190,4120):
            rows.append([t,49,100])
            a[t*48:t*48+48000]+=.01*_sample(rng,49,100)
        y,m,h,c=kd.learn(a,rows)
        e=kd.separate(y,m,h,rows)
        self.assertEqual(c,{49:5})
        self.assertTrue(all(i['support']>0 for i in e))

    def test_fixed_bounce(self):
        z=self.x.copy()
        z[1000:3000]=.1
        out=verification.review_shells(z,z,z,z,[],[dict(ms=60)],1.)
        self.assertTrue(np.array_equal(z,out))

    def test_clip(self):
        with self.assertRaises(ValueError):
            verification.compare(self.x,self.x,self.x+1,[])

    def test_low_support(self):
        self.assertEqual(kd.learn(self.x,[[120,49,88]])[2],{})
