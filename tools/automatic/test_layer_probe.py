import unittest
import numpy as np
from .layer_probe import counts, groups, examples, fit, probe, evaluate


class Layers(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(16).normal(0,.01,(48000,2))
        self.rows = [(200,36,90),(200,49,114),(204,21,111),(240,25,109),(370,51,80)]

    def test_group_across_articulations(self):
        self.assertEqual(groups(reversed(self.rows)),
                         [(200,True,True),(240,False,True),(370,False,False)])

    def test_partial_windows_excluded(self):
        x,y = examples(self.x,self.rows+[(10,49,102),(910,42,99)])
        self.assertEqual(x.shape,(3,74))
        np.testing.assert_array_equal(y,[[1,1],[0,1],[0,0]])
        self.assertEqual(examples(self.x,[])[0].shape,(0,74))

    def test_separate_labels(self):
        x = np.zeros((80,74))
        y = np.tile([[0,0],[1,1],[0,1],[1,0]],(20,1))
        x[:,:2] = y*2-1
        model = fit(x,y)
        np.testing.assert_array_equal(model(x)>.8,y.astype(bool))
        with self.assertRaises(ValueError):
            fit(x,y*0)
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            fit(x,y)

    def test_use_only_detected_times(self):
        model = lambda x:np.ones((len(x),2))
        self.assertEqual(probe(self.x,[(334,42,90)],model),[(334,1.,1.)])
        self.assertFalse(probe(self.x,[(334,38,103)],model))
        with self.assertRaises(ValueError):
            probe(self.x,self.rows,lambda x:np.zeros((1,2)))

    def test_one_to_one(self):
        self.assertEqual(counts([80,120],[100]),dict(reference=2,predicted=1,matched=1))
        self.assertEqual(counts([210,180],[205,170])['matched'],2)
        self.assertEqual(counts([50],[81])['matched'],0)

    def test_score_voices_separately(self):
        report = evaluate(self.rows,[(201,.93,.2),(243,.12,.87)])
        self.assertEqual(report['metal']['matched'],2)
        self.assertEqual(report['crash']['matched'],1)
        self.assertEqual(report['pair'],dict(reference=1,predicted=0,matched=0))
        with self.assertRaises(ValueError):
            evaluate(self.rows,[],threshold=-.1)
