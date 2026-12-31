import unittest

import numpy as np

from . import attack_fit, strike_benchmark as benchmark, strikes
from .wash_benchmark import _sample


class AttackFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.labels, _ = benchmark.synthetic(906)
        cls.models = attack_fit.prepare(cls.bank, cls.labels)

    def setUp(self):
        self.rng = np.random.default_rng(128)

    def clip(self, *notes):
        x = np.zeros((15360, 2))
        for ms, n in notes:
            benchmark._add(x, _sample(self.rng, n, 90), ms, 1.)
        return x

    def test_simultaneous_and_mask(self):
        x = self.clip((0, 38), (0, 53), (0, 42))
        found = [(t, k) for t, k, v in attack_fit.detect(self.models, x) if v > .15]
        self.assertEqual(len(benchmark._matches([(0, 'bell'), (0, 'closed hat')], found, 12)), 2)
        self.assertFalse(any(k == 'snare' for t, k in found))

    def test_staggered_toms(self):
        x = self.clip((0, 45), (48, 50))
        found = [(t, k) for t, k, v in attack_fit.detect(self.models, x) if v > .15]
        self.assertEqual(len(benchmark._matches([(0, 'tom-45'), (48, 'tom-50')], found, 12)), 2)

    def test_repeat(self):
        x = self.clip((0, 42), (56, 42))
        found = [(t, k) for t, k, v in attack_fit.detect(self.models, x) if v > .15]
        self.assertEqual(len(benchmark._matches([(0, 'closed hat'), (56, 'closed hat')],
                                                found, 12)), 2)

    def test_anchor_alone_cannot_insert_hit(self):
        self.assertEqual(attack_fit._fuse([], [(0, 'ride', .9)], {'ride': 1.}, .2), [])
        hit = [(64, 'ride', .8)]
        self.assertEqual(attack_fit._fuse(hit, hit, {}, .25),
                         attack_fit._fuse(hit, hit, {'ride': .9}, .25))

    def test_review_exclusions(self):
        x = self.clip((0, 45), (48, 50))
        before = x.copy()
        rows = [(160, 45, 80)]
        kw = dict(detector=attack_fit.detect, threshold=.15)
        hits, skipped = strikes.review(x, rows, self.labels, self.models, **kw)
        self.assertFalse(skipped)
        self.assertTrue(any(k == 'tom-50' and abs(t-208) <= 12 for t, k, v in hits))
        self.assertFalse(any(k == 'tom-45' and abs(t-160) <= 16 for t, k, v in hits))
        self.assertFalse(strikes.review(x, rows, self.labels, self.models,
                                        protected=[(160, 240)], **kw)[0])
        np.testing.assert_array_equal(x, before)
        self.assertEqual(rows, [(160, 45, 80)])

    def test_pitch_only_kit(self):
        model = attack_fit.prepare({(45, 60): self.bank[45, 60]}, {})
        hits = attack_fit.detect(model, self.clip((0, 45)))
        self.assertTrue(any(k == 'tom-45' and v > .15 for t, k, v in hits))

    def test_silence_and_invalid(self):
        x = self.clip()
        self.assertFalse(attack_fit.detect(self.models, x))
        for bad in (x[:-1], x[:, 0], x.astype('i'), np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                attack_fit.detect(self.models, bad)

    def test_benchmark_opt_in(self):
        case = ('tom', 0, self.clip((0, 47)), [(0, 'tom-47')])
        old = list(benchmark.observations(self.bank, self.labels, [case]))
        new = list(benchmark.observations(self.bank, self.labels, [case], include_attack=True))
        self.assertEqual(old[0], new[0][:5])
        self.assertEqual(benchmark.measure(new)['M38', 'tom', 0]['matched'], 1)

    def test_short_voice_discount_is_local(self):
        self.assertIn('closed hat', self.models.short)
        self.assertNotIn('crash', self.models.short)
        hits = [(0, 'crash', .8), (0, 'closed hat', .2), (60, 'closed hat', .2)]
        result = list(attack_fit._discount_short(hits, self.models.short))
        self.assertLess(result[1][2], .15)
        self.assertEqual(result[0], hits[0])
        self.assertEqual(result[2], hits[2])

    def test_gain_invariance(self):
        x = self.clip((0, 38), (8, 49), (56, 42))
        a = attack_fit.detect(self.models, x)
        b = attack_fit.detect(self.models, .02*x)
        self.assertEqual([(t, k) for t, k, v in a], [(t, k) for t, k, v in b])
        np.testing.assert_allclose([v for t, k, v in a], [v for t, k, v in b])
