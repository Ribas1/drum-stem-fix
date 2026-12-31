import unittest
from unittest.mock import patch

import numpy as np

from . import strike_benchmark as benchmark
from . import strikes
from .wash_benchmark import _sample


class StrikeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank, cls.labels, _ = benchmark.synthetic(906)
        cls.models = strikes.prepare(bank, cls.labels)

    def setUp(self):
        self.rng = np.random.default_rng(128)

    def clip(self, *notes):
        x = np.zeros((15360, 2))
        for ms, n in notes:
            benchmark._add(x, _sample(self.rng, n, 90), ms, 1.)
        return x

    def test_fill_timing(self):
        x = self.clip((0, 45), (48, 50))
        known = [(0, 'tom-45'), (48, 'tom-50')]
        found = [(t, k) for t, k, v in strikes.detect(self.models, x) if v > .15]
        self.assertEqual(len(benchmark._matches(known, found, 12)), 2, found)

    def test_two_cymbals_and_snare(self):
        x = self.clip((0, 38), (0, 53), (0, 42))
        scores = {k: v for t, k, v in strikes.detect(self.models, x) if abs(t) <= 12}
        self.assertGreater(scores.get('bell', 0), .15)
        self.assertGreater(scores.get('closed hat', 0), .15)
        self.assertNotIn('snare', scores)

    def test_mixed_and_scale(self):
        x = self.clip((0, 47), (32, 49))
        before = x.copy()
        a = strikes.detect(self.models, x)
        b = strikes.detect(self.models, x * .01)
        self.assertEqual([(t, k) for t, k, v in a], [(t, k) for t, k, v in b])
        np.testing.assert_allclose([v for t, k, v in a], [v for t, k, v in b])
        np.testing.assert_array_equal(x, before)
        self.assertTrue(any(abs(t-32) <= 12 and k == 'crash' and v > .15 for t, k, v in a))

    def test_silence_and_bad_inputs(self):
        x = self.clip()
        self.assertEqual(strikes.detect(self.models, x), [])
        with self.assertRaises(ValueError):
            strikes.prepare({}, {})
        with self.assertRaises(ValueError):
            strikes.detect(self.models, x[:-1])
        with self.assertRaises(ValueError):
            strikes.detect(self.models, x.astype(np.int16))
        x[0] = np.nan
        with self.assertRaises(ValueError):
            strikes.detect(self.models, x)

    def test_review_preserves_mapped_protected_and_boundary_events(self):
        rows = [(0, 36, 90), (200, 49, 90), (240, 38, 90), (960, 42, 90)]
        source = np.zeros((48000, 2), dtype='f')
        original = list(rows)
        proposals = [[(0, 'crash', .8), (40, 'tom-47', .5), (72, 'ride', .9)],
                     [(0, 'tom-47', .8), (32, 'ride', .8)]]
        with patch.object(strikes, 'detect', side_effect=proposals):
            hits, skipped = strikes.review(source, rows, self.labels, self.models,
                                           protected=[(270, 320)])
        self.assertEqual(hits, [(240, 'tom-47', .8)])
        self.assertEqual(skipped, [0, 960])
        self.assertEqual(rows, original)
        self.assertFalse(source.any())

    def test_one_to_one_nearest_and_set_scoring(self):
        truth = [(0, 'crash'), (16, 'crash')]
        self.assertEqual(benchmark._matches(truth, [(10, 'crash')], 12), {1: 6})
        self.assertEqual(len(benchmark._matches(truth, [(8, 'crash'), (-9, 'crash')], 12)), 2)
        case = ('repeat', 16, truth, [], [(0, 'crash', .8), (16, 'ride', .9)])
        results = benchmark.measure([case])
        stats = results['M37', 'repeat', 16]
        self.assertEqual((stats['matched'], stats['predicted'], stats['exact']), (1, 2, 0))
        voices = benchmark.measure([case], by_voice=True)
        self.assertEqual(voices['M37', 'ride']['predicted'], 1)
        self.assertEqual(voices['M37', 'ride']['matched'], 0)

    def test_real_review_window(self):
        x = self.clip((0, 45), (48, 50))
        hits, skipped = strikes.review(x, [(160, 45, 80)], self.labels, self.models)
        self.assertFalse(skipped)
        self.assertTrue(any(abs(t-208) <= 12 and k == 'tom-50' for t, k, v in hits))
        self.assertFalse(any(k == 'tom-45' and abs(t-160) <= 16 for t, k, v in hits))
        masked, _ = strikes.review(x, [], self.labels, self.models, extra=[160],
                                   protected=[(145, 230)])
        self.assertFalse(masked)

    def test_bad_review_settings(self):
        x = self.clip()
        for options in [dict(protected=[(20, 10)]), dict(extra=[-1]),
                        dict(threshold=float('nan'))]:
            with self.assertRaises(ValueError):
                strikes.review(x, [], self.labels, self.models, **options)

    def test_continuous_review_with_omissions(self):
        counts = benchmark.review_check()
        self.assertFalse(counts['skipped'])
        self.assertGreater(counts['matched'], .65 * counts['expected'])
        self.assertLess(counts['predicted'] - counts['matched'], 15)
