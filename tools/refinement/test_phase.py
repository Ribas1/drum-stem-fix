import numpy as np
import unittest
from refinement.phase import suggestions


class Timing(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1500,8))
        self.x[600:620,3:] = 12
        self.beats = [200,400,800,1000]

    def test_strike(self):
        hits = suggestions(self.x,self.x,self.beats,[558,800],200)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['ms'],558)
        self.assertLessEqual(abs(hits[0]['proposed_ms']-600),3)

    def test_no_second_attack(self):
        for other in (self.x*0, np.roll(self.x,10,axis=0)):
            self.assertFalse(suggestions(self.x,other,self.beats,[558],200))

    def test_unstable_or_sparse(self):
        for anchors in ([200,400,845,1000],[200,1000]):
            self.assertFalse(suggestions(self.x,self.x,anchors,[558],200))

    def test_nearby_kick(self):
        self.assertFalse(suggestions(self.x,self.x,self.beats,[558,608],200))
