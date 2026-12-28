import unittest
import numpy as np
from .repeated_cymbals import bands, residual, plan, render, assign


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.p = np.ones((300,3,3))*1e-8
        self.hit = np.array([[8,6,3],[6,4,2],[3,2,1.]])*1e-5
        self.p[99:103] += self.hit*.6
        self.p[103:124] += self.hit
        self.rows = [(600,49,100),(1000,42,90),(1002,36,105)]

    def test_existing_tail_subtracted(self):
        tail = self.hit[None]*10**(-12*(np.arange(300)-100)[:,None,None]/1000)
        clean = residual(self.p,1000,250)
        mixed = residual(self.p+tail,1000,250)
        self.assertAlmostEqual(mixed['level'],clean['level'],delta=.25)
        self.assertEqual(plan(tail,tail,tail,self.rows),[])

    def test_alternation_requires_stereo_evidence(self):
        self.assertEqual(assign(.7,110),110)
        self.assertEqual(assign(-.3,49),49)
        self.assertEqual(assign(2,110),49)
        self.assertEqual(assign(-2,49),110)

    def test_layering_and_anchor(self):
        for notes in [[36],[38],[42],[42,36],[42,38]]:
            rows = [(600,49,100)]+[(1000,n,90) for n in notes]
            hits = plan(self.p,self.p,self.p*.5,rows)
            self.assertEqual([r['ms'] for r in hits],[1000])
            self.assertEqual(plan(self.p,self.p,self.p*.5,rows[1:]),[])

    def test_no_duplicates_pads_or_conflicting_views(self):
        for t in (970,1000,1100):
            self.assertFalse(plan(self.p,self.p,self.p,self.rows+[(t,110,100)]))
        self.assertFalse(plan(self.p,self.p,self.p,self.rows,[900]))
        self.assertFalse(plan(self.p,self.p*0,self.p,self.rows))
        self.assertIsNone(residual(self.p,1000,100))

    def test_audio_contract(self):
        for x in (np.zeros(960),np.full((960,2),np.nan),np.zeros((950,2))):
            with self.assertRaises(ValueError):
                bands(x)
        x = np.zeros((96000,2))
        with self.assertRaises(ValueError):
            render(x,x,self.rows,[dict(ms=1000)],[])

    def test_calibration_and_unchanged_input(self):
        x = np.zeros((96000,2))
        clip = np.random.default_rng(42).normal(0,.01,(24000,2))
        target = x.copy()
        target[48000:72000] = clip*.5
        level = residual(bands(target),1000,250)['level']
        hit = dict(ms=1000,note=49,velocity=99,gap=250,target_db=level)
        rows,audio,log = render(x,x,self.rows,[hit],[clip])
        self.assertFalse(x.any())
        self.assertTrue(set(self.rows)<=set(rows))
        self.assertEqual(log[0]['trim_db'],-6)
        self.assertFalse(audio[:48000].any())
        self.assertFalse(audio[72000:].any())
        self.assertLess(log[0]['after'],.1)
