import unittest
import numpy as np
from . import timbre as tm


class TestTimbre(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(42).normal(0,.01,(48000,2))
        self.ts=[100,550]
        self.zero=np.zeros_like(self.x)

    def test_identity(self):
        profile=np.zeros((2,2,7))
        np.testing.assert_allclose(tm.shape(self.x,self.ts,profile),self.x,atol=1e-10)
        a=tm.fingerprint(self.x,self.ts)
        np.testing.assert_allclose(tm.error(a,a),0)
        np.testing.assert_allclose(tm.learn(a,a,tm.fingerprint(self.zero,self.ts)),0,atol=1e-6)

    def test_correct_voice_wins_without_changing_shell(self):
        low=self.x.copy()
        low[1:]+=self.x[:-1]
        shell=self.x*.05
        saved=shell.copy()
        (voice,matched,_),scores=tm.select_voice(self.x+shell,shell,
            [('old',low),('new',self.x),('silent',self.zero)],self.ts,self.ts,'old')
        self.assertEqual(voice,'new')
        self.assertNotIn('silent',scores)
        np.testing.assert_array_equal(saved,shell)
        np.testing.assert_allclose(self.x,matched,atol=1.e-7)

    def test_decay_does_not_change_onsets(self):
        out=tm.follow_decay(self.x,self.zero,self.x,self.ts)
        np.testing.assert_allclose(out,self.x,atol=1e-10)

    def test_sparse_toms_and_overlap(self):
        rows=[[100,47,105],[100,36,99],[550,45,95]]
        info=tm.tom_audit(self.x,self.x,rows)
        self.assertEqual([r['overlap'] for r in info],[True,False])
        out,report=tm.match_recording(self.x,self.x,self.x,rows,{})
        np.testing.assert_array_equal(out,self.x)
        self.assertEqual(report['tom45']['reason'],'sparse')

    def test_protected_and_unrelated(self):
        events=[[t,38,96] for t in (100,350,600)]
        out,report=tm.match_recording(self.x,self.x,self.x,events,{},[(320,750)])
        self.assertEqual(report['snare']['times'],[100])
        np.testing.assert_array_equal(out,self.x)

    def test_separate_by_tom_pitch(self):
        x=np.tile(self.x,(6,1))
        rows=[[100+i*300,45 if i%2 else 47,85] for i in range(18)]
        out,report=tm.match_recording(x,x,x,rows,{})
        self.assertEqual(set(report),{'tom45','tom47'})
        for row in report.values():
            self.assertEqual(row['test'],3)
            self.assertFalse(row['accepted'])
        np.testing.assert_array_equal(x,out)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            tm.fingerprint(self.x,[910])
        with self.assertRaises(ValueError):
            tm.match_group(self.x,self.x,self.x,[100]*9,tm.TOM)
        with self.assertRaises(ValueError):
            tm.select_voice(self.x,self.zero,[],self.ts,self.ts,'missing')

    def test_known_tom_colour(self):
        x=np.tile(self.x,(3,1))
        t=[100+i*300 for i in range(9)]
        profile=np.tile(np.linspace(-3,3,len(tm.TOM)-1),(2,2,1))
        ref=tm.shape(x,t,profile,tm.TOM,tm.SHORT)
        edits,report=tm.match_group(ref,x,x,t,tm.TOM)
        self.assertEqual(len(edits),9)
        self.assertLess(report['after'],report['before'])
