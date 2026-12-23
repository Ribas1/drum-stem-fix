import unittest
from benchmark import matches, correction


class Controls(unittest.TestCase):
    def test_duplicates_and_boundary(self):
        self.assertEqual(matches([10, 10, 25], [10, 20, 40], 5), ([0, 5], 1, 1))
        self.assertEqual(matches([], [10], 0), ([], 0, 1))

    def test_crossing_windows(self):
        self.assertEqual(matches([8, 11], [10, 13], 2), ([-2, -2], 0, 0))

    def test_gain(self):
        ref = [.1, .2, .15, .12, .3]
        for db in (-6, -2, 0, 2, 6):
            observed = [a * 10 ** (db / 20) for a in ref]
            observed[-1] = .01
            self.assertAlmostEqual(correction(ref, observed), max(-3, min(3, -db)))

    def test_abstain(self):
        self.assertIsNone(correction([.1] * 4, [0, .1, .1, .1]))
        self.assertIsNone(correction([], []))

    def test_bad_inputs(self):
        for args in (([5, 1], [], 1), ([], [], -1)):
            with self.assertRaises(ValueError):
                matches(*args)
        for args in (([], [1]), ([float('nan')], [1])):
            with self.assertRaises(ValueError):
                correction(*args)

    def test_one_pass_stream(self):
        self.assertEqual(matches(iter([1, 2]), iter([1, 2]), 0), ([0, 0], 0, 0))
