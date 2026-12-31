import unittest

import numpy as np
from scipy.signal import resample_poly

from . import attack_fit, strike_benchmark as benchmark, strikes, tom_guard
from .wash_benchmark import _sample


class TomGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.labels, _ = benchmark.synthetic(909)
        cls.kit = tom_guard.prepare(cls.bank, cls.labels)

    def setUp(self):
        self.rng = np.random.default_rng(539)

    def clip(self, *notes):
        x = np.zeros((15360, 2))
        for t, note, rate in notes:
            y = _sample(self.rng, note, 90)
            benchmark._add(x, resample_poly(y, rate, 100, axis=0), t, 1.)
        return x

    def toms(self, x, kit=None):
        hits = tom_guard.detect(kit or self.kit, x)
        return [(t, k) for t, k, v in hits if k.startswith('tom-') and v > .15]

    def test_detuned_shells(self):
        for note in (36, 38):
            for rate in (95, 97, 103, 105):
                with self.subTest(note=note, rate=rate):
                    self.assertFalse(self.toms(self.clip((0, note, rate))))

    def test_detuned_single_tom_has_no_neighbor(self):
        for rate in (95, 104):
            x = self.clip((0, 45, rate))
            hits = self.toms(x)
            self.assertEqual(len(hits), 1)
            self.assertTrue(benchmark._matches([(0, 'tom-45')], hits, 12))

    def test_same_tuning_different_voices(self):
        x = self.clip((0, 45, 104), (48, 50, 104))
        truth = [(0, 'tom-45'), (48, 'tom-50')]
        self.assertEqual(len(benchmark._matches(truth, self.toms(x), 12)), 2)

    def test_weak_tom_and_oppositely_shifted_snare(self):
        x = self.clip((0, 38, 105))
        x += .35*self.clip((27, 45, 95))
        hits = self.toms(x)
        self.assertEqual(len(hits), 1)
        self.assertTrue(benchmark._matches([(27, 'tom-45')], hits, 12))

    def test_spectral_change_at_constant_level(self):
        levels = np.zeros((len(strikes._STEPS), 25))
        levels[:12, 4] = 1.
        levels[12:, 8] = 1.
        self.assertEqual(tom_guard._support(levels), 1.)

    def test_cymbal_evidence_exact(self):
        for note in self.labels:
            x = self.clip((0, 38, 104), (0, note, 101), (48, 45, 102))
            old = attack_fit.detect(self.kit.base, x)
            new = tom_guard.detect(self.kit, x)
            self.assertEqual([h for h in old if not h[1].startswith('tom-')],
                             [h for h in new if not h[1].startswith('tom-')])

    def test_stationary_and_transient(self):
        levels = np.ones((len(strikes._STEPS), 25))
        self.assertEqual(tom_guard._support(levels), 0.)
        levels[12:] *= 3.
        self.assertEqual(tom_guard._support(levels), 1.)

    def test_calibration_excludes_false_reference(self):
        bank = {(45, 60): self.bank[42, 60], (50, 60): self.bank[50, 60]}
        kit = tom_guard.prepare(bank, {})
        self.assertTrue(kit.alternatives)
        for keys, _, _ in kit.alternatives:
            self.assertEqual(keys, kit.base.pitch[0][1])
            self.assertEqual({name for t, name in keys}, {'tom-50'})
        self.assertTrue(self.toms(self.clip((0, 50, 96)), kit))

    def test_no_tom_kit(self):
        kit = tom_guard.prepare({(42, 60): self.bank[42, 60]}, self.labels)
        self.assertFalse(kit.alternatives)
        x = self.clip((0, 42, 100))
        self.assertEqual(attack_fit.detect(kit.base, x), tom_guard.detect(kit, x))

    def test_preserve_mapped_and_protected(self):
        x = self.clip((0, 45, 104), (48, 50, 104))
        before = x.copy()
        rows = [(160, 45, 80)]
        kw = dict(detector=tom_guard.detect, threshold=.15)
        hits, skipped = strikes.review(x, rows, self.labels, self.kit, **kw)
        self.assertFalse(skipped)
        self.assertEqual([k for t, k, v in hits], ['tom-50'])
        self.assertFalse(strikes.review(x, rows, self.labels, self.kit,
                                        protected=[(160, 240)], **kw)[0])
        np.testing.assert_array_equal(x, before)
        self.assertEqual(rows, [(160, 45, 80)])

    def test_gain_invariance_and_validation(self):
        x = self.clip((0, 38, 104), (48, 45, 104))
        self.assertEqual(self.toms(x), self.toms(.01*x))
        self.assertFalse(tom_guard.detect(self.kit, np.zeros_like(x)))
        for bad in (x[:-1], x[:, 0], x.astype('i'), np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                tom_guard.detect(self.kit, bad)

    def test_benchmark_opt_in(self):
        case = ('tom', 0, self.clip((0, 47, 105)), [(0, 'tom-47')])
        old = list(benchmark.observations(self.bank, self.labels, [case], include_attack=True))
        new = list(benchmark.observations(self.bank, self.labels, [case], include_guard=True))
        self.assertEqual(old[0], new[0][:-1])
        self.assertEqual(benchmark.measure(new)['M39', 'tom', 0]['exact'], 1)
