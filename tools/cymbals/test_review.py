import unittest
import numpy as np
from review import review
from benchmark import score


class Checks(unittest.TestCase):
    def setUp(self):
        self.x = np.full((1200, 4), -35.)
        self.x[300:450, 1:] = -5
        self.notes = [(300, 49), (300, 38)]

    def test_sustain_both_directions(self):
        short = self.x.copy()
        short[350:450, 1:] = -17
        for a, b, expected in [(self.x, short, 'short sustain'), (short, self.x, 'long sustain')]:
            flags = review(a, a, b, self.notes)
            self.assertEqual([f['kind'] for f in flags], [expected])

    def test_missing_and_extra(self):
        blank = np.full_like(self.x, -35.)
        flags = review(self.x, self.x, blank, [(300, 38)])
        self.assertEqual(len(flags), 1)
        self.assertLessEqual(abs(flags[0]['ms']-300), 40)
        self.assertEqual(flags[0]['kind'], 'missing strike')
        self.assertEqual(review(blank, blank, self.x, self.notes)[0]['kind'], 'extra strike')

    def test_no_change_or_inconsistent_cleanup(self):
        self.assertFalse(review(self.x, self.x, self.x, self.notes))
        self.assertFalse(review(np.full_like(self.x, -35.), self.x, self.x, self.notes))

    def test_delayed_width_after_snare(self):
        x = self.x.copy()
        x[300:450, 1] = -35
        z = x.copy()
        z[300:335, 2:] += 3
        self.assertEqual(review(x, x, z, [(220, 38), (300, 42)])[0]['kind'], 'late accent')
        self.assertFalse(review(x, x, x, [(220, 38), (300, 42)]))

    def test_scoring(self):
        event = dict(ms=100, kind='missing strike')
        self.assertEqual(score([event], [event, event])[event['kind']]['extra'], 1)
        self.assertEqual(score([event], [dict(ms=141, kind=event['kind'])])[event['kind']]['found'], 0)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            review(self.x[:-1], self.x, self.x, self.notes)

    def test_unmatched_kit_gap_is_a_region_not_a_new_hit(self):
        x = np.full((3000, 4), -4.)
        z = np.full_like(x, -9.)
        z[1000:1600] = -30
        flags = review(x, x, z, [])
        self.assertEqual([e['kind'] for e in flags], ['sustain gap'])
        self.assertTrue(1000 < flags[0]['ms'] < 1600)
