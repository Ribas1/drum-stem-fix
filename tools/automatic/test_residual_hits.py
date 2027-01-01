import unittest
import numpy as np
from . import residual_hits as rh


class ResidualReviewTests(unittest.TestCase):
    def setUp(self):
        time=np.arange(48000)/48000
        def tone(freq):
            return np.repeat((np.sin(2*np.pi*freq*time)*.025)[:,None],2,axis=1)
        self.old=tone(110)+tone(215)
        self.target=tone(110)*.52+tone(215)
        self.rows=[[400,47,105],[470,36,110]]
        self.flags=[(400,'tom',47)]

    def test_short_tom(self):
        saved=self.old.copy()
        result,records=rh.review(self.target,self.old,self.rows,self.flags,{})
        self.assertTrue(records[0]['accepted'])
        self.assertLess(records[0]['after'],records[0]['before'])
        np.testing.assert_array_equal(result[:396*48],saved[:396*48])
        np.testing.assert_array_equal(result[463*48:],saved[463*48:])
        np.testing.assert_array_equal(saved,self.old)

    def test_immutable_lock(self):
        for lock in ([(396,400)],[(402,420)],[(385,600)]):
            y,log=rh.review(self.target,self.old,self.rows,self.flags,{},lock)
            self.assertFalse(log[0]['accepted'])
            np.testing.assert_array_equal(y,self.old)

    def test_silence_does_not_invent_hits(self):
        empty=self.old*0
        flags=[(300,'kick','possible omission'),(600,'snare','possible omission')]
        y,log=rh.review(empty,empty,[],flags,{36:self.old,38:self.old})
        self.assertFalse(any(item['accepted'] for item in log))
        self.assertFalse(y.any())

    def test_shifted_flag_is_not_a_kick(self):
        flags=[(400,'kick','possible extra')]
        y,log=rh.review(self.target,self.old,[[400,49,80],[428,36,80]],flags,{})
        self.assertEqual(log[0]['decision'],'different onset')
        np.testing.assert_array_equal(y,self.old)

    def test_layer_is_not_an_automatic_crash(self):
        flags=[(400,'crash','possible layer')]
        y,log=rh.review(self.old,self.old,[[400,42,90]],flags,{49:self.old})
        self.assertFalse(log[0]['accepted'])
        np.testing.assert_array_equal(y,self.old)

    def test_boundaries(self):
        flags=[(10,'tom',47),(900,'tom',47)]
        y,log=rh.review(self.target,self.old,[],flags,{})
        self.assertTrue(all(r['decision']=='boundary' for r in log))
        np.testing.assert_array_equal(y,self.old)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            rh.review(self.target,self.old[:-1],[],[],{})
        with self.assertRaises(ValueError):
            rh.review(self.target,self.old,[],[],{38:self.old[:300]})
        with self.assertRaises(ValueError):
            rh.review(self.target,self.old,[],[],{},[(20,10)])
        with self.assertRaises(ValueError):
            rh.profile(self.old,12)
