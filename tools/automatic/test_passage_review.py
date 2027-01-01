import unittest
import numpy as np
from . import passage_review as pr


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.tail = np.exp(-np.arange(38)[:,None]/8)*np.ones((1,16))
        self.peers = [self.tail]*10
        self.labels = {42:'closed hat',49:'crash'}

    def test_isolated_decay(self):
        self.assertLessEqual(pr.evidence(self.peers,self.tail)[1],1.)
        self.assertIsNone(pr.evidence(self.peers[:7],self.tail))
        self.assertIsNone(pr.evidence(self.peers,np.zeros_like(self.tail)))

    def test_layer_under_ringing(self):
        x = self.tail.copy()
        x[17:] += .28*self.tail[:-17]
        t,s,r = pr.evidence(self.peers,x)
        self.assertLessEqual(abs(t-68),12)
        self.assertEqual(pr.tier('repeat',s,round(r*16)),'candidate')

    def test_single_band(self):
        x = self.tail.copy()
        x[17:,0] += 1
        self.assertLessEqual(pr.evidence(self.peers,x)[1],1.)

    def test_building_tail(self):
        x = np.ones_like(self.tail)
        x[17:] *= 2
        self.assertLessEqual(pr.evidence(self.peers,x)[1],1.)

    def test_shape_and_level(self):
        x = np.random.default_rng(42).normal(size=(15360,2))
        np.testing.assert_allclose(pr.trace(x),pr.trace(x*.25))
        with self.assertRaises(ValueError):
            pr.trace(x[:-1])

    def test_routing(self):
        self.assertEqual(pr.tier('unusual kick',10,5),'diagnostic')
        self.assertEqual(pr.tier('tom',2,0),'hold')
        self.assertEqual(pr.tier('centered tom',1.2,1),'candidate')
        self.assertEqual(pr.tier('cymbal',.95,3),'hold')
        self.assertEqual(pr.tier('cymbal',.70,4),'candidate')
        self.assertEqual(pr.tier('repeat',2,11),'hold')

    def test_passage_excludes_center(self):
        x = np.ones((60000,2))
        a = pr.context(x,610)
        x[610*48:700*48] = 3
        np.testing.assert_array_equal(a,pr.context(x,610))

    def test_held_out_and_locked(self):
        x = np.random.default_rng(10).normal(size=(48000*21,2)).astype('f')
        rows = [(t,36,90) for t in range(1000,20001,500)]
        a = pr.passage_votes(x,rows,self.labels)
        b = pr.passage_votes(x,rows+[(2000,49,100)],self.labels)
        self.assertEqual(a[2000,'cymbal'], b[2000,'cymbal'])
        c = pr.passage_votes(x,rows,self.labels,[(2500,2600)])
        self.assertNotIn((2000,'tom'),c)

    def test_no_mutations(self):
        x = np.zeros((48000,2))
        rows = [(500,36,100)]
        result = pr.review(x,rows,self.labels)
        self.assertFalse(any(result.values()))
        self.assertFalse(x.any())
        self.assertEqual(rows,[(500,36,100)])
