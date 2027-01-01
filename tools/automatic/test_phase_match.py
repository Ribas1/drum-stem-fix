import unittest
import numpy as np
from . import phase_match as pm


class PhaseMatchTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0, .018, (48000, 2))
        self.zero = np.zeros_like(self.x)
        self.rows = [[100,36,96],[100,49,95],[500,38,100]]
        self.labels = {49:'crash'}

    def test_identity(self):
        out, log = pm.refine(self.x,self.x,self.x,self.rows,self.labels,{})
        np.testing.assert_array_equal(out,self.x)
        self.assertFalse(log)

    def test_voice_attribution(self):
        bank = {47:np.tile([1.,0.],(3,1)),36:np.tile([0.,1.],(3,1))}
        share = pm.ownership(np.tile([.1,.9],(3,1)),47,[36],bank)
        np.testing.assert_allclose(share,bank[47])
        self.assertFalse(pm.ownership(bank[36],47,[36],bank).any())
        self.assertFalse(pm.ownership(bank[47],47,[38],bank).any())

    def test_overlapping_tom_without_reference(self):
        y, log = pm.refine(self.x,self.x*.6,self.x*.6,
                           [[100,47,105],[100,36,100]],{}, {})
        self.assertFalse(log)
        np.testing.assert_array_equal(y,self.x*.6)

    def test_protect_release(self):
        trial = self.x.copy()
        trial[12500:14000] *= .12
        self.assertFalse(pm.tom_guard(self.x,self.x,trial,0,[100]))
        self.assertTrue(pm.tom_guard(self.x,trial,self.x,0,[100]))

    def test_source_transfer_and_exclusions(self):
        target = self.x.copy()
        target[5400:9400] *= .4
        saved = self.x.copy()
        y, log = pm.refine(target,self.x,self.zero,[[100,49,90]],self.labels,{})
        self.assertTrue(log)
        self.assertLess(log[0]['after'],log[0]['before'])
        np.testing.assert_array_equal(saved,self.x)
        np.testing.assert_array_equal(y[15000:],saved[15000:])
        for lock in ([(100,100)],[(305,400)],[(0,70)]):
            y,log = pm.refine(target,self.x,self.zero,[[100,49,90]],self.labels,{},lock)
            np.testing.assert_array_equal(y,self.x)
            self.assertFalse(log)

    def test_kit_bank(self):
        bank = pm.template_bank({47:[self.x],36:[self.zero]})
        self.assertEqual(list(bank),[47])
        np.testing.assert_allclose(bank[47].sum(1),1)

    def test_invalid_alignment(self):
        with self.assertRaises(ValueError):
            pm.refine(self.x,self.x[:-1],self.x,self.rows,self.labels,{})
        with self.assertRaises(ValueError):
            pm.refine(self.x,self.x,self.x,self.rows,self.labels,{},[(12,5)])

    def test_unchanged_outside_window(self):
        change = pm.modify(self.x,np.ones((3,2,7)),pm.tm.METAL,100)
        self.assertGreater(abs(change).max(),0)
        self.assertFalse(change[130*48:].any())
        self.assertFalse(change[:12*48].any())
