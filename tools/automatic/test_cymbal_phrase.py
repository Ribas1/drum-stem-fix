import unittest
from pathlib import Path
import tempfile
import numpy as np
from .cymbal_phrase import path,plan,update,phrases,review
from .pipeline import phrase_cymbals


class Phrase(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(32).normal(0,.01,(245000,2))
        self.rows = [(400*i,49 if i<=6 or i==10 else 18,110) for i in range(1,11)]
        self.rows.extend([(4000,42,70),(2800,36,120)])
        self.labels = {49:'crash',18:'open hat',42:'closed hat'}

    def test_middle_and_final_layer(self):
        groups = plan(self.x,self.rows,self.labels)
        final = update(self.rows,groups)
        self.assertEqual(len([r for r in final if r[1]==49]),10)
        self.assertIn((2800,36,120),final)
        self.assertNotIn((4000,42,70),final)

    def test_music_change(self):
        features = np.zeros((10,10))
        features[6:] = 7
        voices = [49]*6+[18]*4
        self.assertEqual(path(features,voices),voices)

    def test_end_context(self):
        self.assertEqual(path(np.zeros((9,10)),[49]*5+[18]*3+[49]),[49]*9)

    def test_protect(self):
        groups = plan(self.x,self.rows,self.labels,[2800])
        self.assertIn((2800,18,110),update(self.rows,groups))

    def test_no_duplicate(self):
        seq = list(phrases(list(range(0,3200,200))))
        ticks = sum(seq,[])
        self.assertEqual(len(ticks),len(set(ticks)))

    def test_silence_veto(self):
        groups = plan(self.x,self.rows,self.labels)
        audio,rows,log,_ = review(self.x,self.x,self.x*0,self.x*0,self.rows,groups)
        self.assertEqual(rows,sorted(self.rows))
        self.assertEqual(log[0]['decision'],'keep')

    def test_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = phrase_cymbals(out,self.x,self.x,self.x*0,[],self.labels,None)
            self.assertEqual(rows,[])
            self.assertTrue((out/'phrases.json').exists())
