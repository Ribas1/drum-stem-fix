import unittest
import numpy as np
from .performance import collapse, separate, refine, local_grid
from .onsets import stats, energy


class Performance(unittest.TestCase):
    def setUp(self):
        self.a = np.full((3000,8),-50.)
        self.pairs = [(200,245),(500,545),(810,855)]

    def test_isolated_or_fast_roll(self):
        self.assertFalse(collapse(self.a,self.pairs[:1]))
        self.assertFalse(collapse(self.a,[(200,245),(290,335),(380,425)]))

    def test_independent_bass_attacks(self):
        for t,u in self.pairs:
            self.a[u:u+22,1] += 15
            self.a[u:u+22,3] += 8
        self.assertFalse(collapse(self.a,self.pairs))

    def test_equal_doubles(self):
        self.assertFalse(collapse(self.a,self.pairs))

    def test_no_reset(self):
        for t,u in self.pairs:
            self.a[u:u+22,3] += 8
        self.assertEqual(collapse(self.a,self.pairs),{200,500,810})

    def test_stereo_silence(self):
        self.assertFalse(list(stats(energy(np.zeros((48000,2))))))

    def test_subdivision(self):
        self.assertIsNone(local_grid([100,300]))
        self.assertAlmostEqual(local_grid([10,210,410,810,1010]),200)

    def test_missing_stroke_and_control(self):
        self.a[500:530,2:7] = -22
        rows = [(425,36,99)]
        self.assertTrue(separate(self.a,rows,np.full_like(self.a,-60))[1])
        self.assertFalse(separate(self.a,rows,self.a)[1])

    def test_clean_pass(self):
        rows = [(200,38,95),(550,49,88)]
        after,log = refine([self.a]*3,dict(rows=rows,loops=[],metal=[],review=[]))
        self.assertEqual(rows,after)
        self.assertEqual(log['removed'],[])
