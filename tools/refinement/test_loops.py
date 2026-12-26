import unittest
import numpy as np
from refinement.loops import inspect


class Checks(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((1000,8))
        for t in (460,545):
            self.a[t:t+15,3:8] = 12

    def scan(self, rows, clean=None):
        return inspect(self.a,self.a if clean is None else clean,rows,0,1000)

    def test_split(self):
        result = self.scan([(500,47,90)])
        self.assertEqual(len(result),1)
        self.assertTrue(np.allclose(result[0]['attacks'],[460,545],atol=6))

    def test_missing_corroboration(self):
        self.assertFalse(self.scan([(500,47,90)], np.zeros_like(self.a)))

    def test_existing_attacks(self):
        self.assertFalse(self.scan([(500,47,90),(460,38,70)]))
        self.assertFalse(self.scan([(460,47,90)]))

    def test_roll_and_pairs(self):
        rows = [(t,36,90) for t in [40,82,125]]
        self.assertFalse(self.scan(rows))
        self.assertEqual(len(self.scan(rows[:2]+[(400,36,50),(445,36,90)])),2)
