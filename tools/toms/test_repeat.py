import unittest
import numpy as np

from tom import search


class RepeatTests(unittest.TestCase):
    def test_second_hit_requires_two_attack_bands(self):
        frames = np.full((120, 35), -60.)
        frames[18:51, 12] = -9
        kit = {47: dict(hz=120, reference=-10)}
        rows = [(100, 47, 105), (160, 36, 110)]
        frames[32:34, -1] = -20
        self.assertEqual(search(frames, kit, rows), [])
        frames[32:34, -2] = -20
        hits = search(frames, kit, rows)
        self.assertEqual(len(hits), 1)
        self.assertLessEqual(abs(hits[0]['ms'] - 160), 10)
        self.assertEqual(search(frames, kit, rows + [(160, 47, 88)]), [])

    def test_scoring_is_one_to_one_and_lane_specific(self):
        from benchmark import score
        hits = [dict(ms=70, note=47), dict(ms=120, note=47), dict(ms=400, note=43)]
        result = score([(100, 47), (160, 47), (400, 47)], hits)
        self.assertEqual((result['matched'], result['extra']), (2, 1))
