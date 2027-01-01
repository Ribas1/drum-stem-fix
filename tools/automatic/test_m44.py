import unittest
import numpy as np
from . import quiet_attack as q, isolated_review as ir


class M44Tests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0,.01,(48000,2))
        self.tail = np.exp(-np.arange(38)[:,None]/7)*np.ones((1,16))

    def test_identity(self):
        result = ir.evaluate(self.x,self.x,self.x)
        self.assertFalse(result['passed'])
        self.assertEqual(result['fit'],0)

    def test_attack(self):
        a = self.x.copy()
        a[2880:7680] *= 3
        self.assertTrue(ir.evaluate(a,self.x,a)['passed'])

    def test_tail_rejects(self):
        a = self.x.copy()
        a[2880:7680] *= 3
        b = a.copy()
        b[15000:22000] *= 2
        self.assertFalse(ir.evaluate(a,self.x,b)['passed'])

    def test_alignment(self):
        with self.assertRaises(ValueError):
            ir.evaluate(self.x,self.x[:-1],self.x)

    def test_silence(self):
        z = np.zeros_like(self.x)
        self.assertFalse(ir.evaluate(z,z,z,True)['passed'])
        self.assertIsNone(q.predict(None,self.tail))

    def test_invalid_trace(self):
        with self.assertRaises(ValueError):
            q.descriptors(self.tail[:20])
        with self.assertRaises(ValueError):
            q.descriptors(-self.tail)

    def test_edge(self):
        self.assertFalse(q.selected((40,.999)))
        self.assertFalse(q.selected((68,.7)))
        self.assertTrue(q.selected((68,.99)))

    def test_training(self):
        self.assertIsNone(q.learn([self.tail]*7))
        peers = [self.tail.copy() for _ in range(10)]
        m = q.learn(peers)
        trial = self.tail.copy()
        trial[16:] += self.tail[:-16]*.20
        t,s = q.predict(m,trial)
        self.assertLessEqual(abs(t-64),12)
        self.assertGreater(s,q.predict(m,self.tail)[1])
        self.assertEqual((t,s),q.predict(q.learn(peers),trial))
        np.testing.assert_array_equal(peers[0],self.tail)

    def test_locked(self):
        rows = [(500,42,90)]
        self.assertEqual(q.supplement(self.x,rows,{42:'closed hat'},[(0,900)]),[])
