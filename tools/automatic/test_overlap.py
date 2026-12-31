import unittest

import numpy as np

from . import instrument_audit as audit
from . import overlap
from .overlap_check import compare


class OverlapTests(unittest.TestCase):
    def setUp(self):
        time = np.arange(7680) / 48000
        self.silence = np.zeros((7680, 2))
        self.bank = {}
        self.labels = {49: 'crash', 52: 'China', 42: 'closed hat'}
        for n, freq in [(36, 65), (38, 210), (45, 114), (47, 150),
                        (49, 5500), (52, 7400), (42, 10500)]:
            for v in (60, 90, 110):
                y = np.sin(2 * np.pi * freq * time) * np.exp(-time * (v / 10))
                self.bank[n, v] = (None, None, np.column_stack((y, .8*y)))
        self.models = overlap.prepare(self.bank, self.labels)

    def mix(self, *notes):
        return sum(self.bank[n, 90][2] for n in notes)

    def test_masked_simultaneous_hits(self):
        x = self.mix(36, 38) + .4 * self.mix(45, 47, 49, 52)
        clip = np.vstack((self.silence, x))
        scores, err = overlap.recognize(self.models, clip)
        for key in ('tom-45', 'tom-47', 'crash', 'China', 'kick', 'snare'):
            self.assertGreater(scores[key], .15)
        self.assertLess(scores['closed hat'], .05)
        self.assertTrue(np.isfinite(err))

    def test_no_new_attack(self):
        # Repeat stationary, bin-aligned tones across both halves.
        t = np.arange(15360) / 48000
        y = np.sin(2*np.pi*5500*t) + np.sin(2*np.pi*150*t)
        scores, _ = overlap.recognize(self.models, np.column_stack((y, y)))
        self.assertLess(max(scores.values()), .001)

    def test_scan_preserves_input(self):
        rows = [(160, 36, 88), (160, 49, 85)]
        source = np.vstack((self.silence, self.mix(36, 49), self.silence))
        original = source.copy()
        result = audit.scan(source, rows.copy(), self.labels, self.models, overlap.recognize)
        self.assertEqual(result[0]['mapped'], ['crash', 'kick'])
        self.assertGreater(result[0]['scores']['crash'], .5)
        np.testing.assert_array_equal(source, original)

    def test_invalid_and_silent(self):
        with self.assertRaises(ValueError):
            overlap.prepare({}, {})
        with self.assertRaises(ValueError):
            overlap.recognize(self.models, self.silence)
        with self.assertRaises(ValueError):
            overlap.recognize(self.models, np.full((15360, 2), np.nan))
        self.assertEqual(overlap.recognize(self.models, np.zeros((15360, 2))), ({}, 0.))

    def test_control_denominator_and_holdout(self):
        base = np.vstack((self.silence, self.mix(36)))
        report = compare(self.bank, self.labels, 90, [('kick', base)])
        for version in ('M34', 'M35'):
            for family, count in [('tom', 18), ('cymbal', 27)]:
                stats = report[version, 'kick', family]
                self.assertEqual(stats['controls'], 1)
                self.assertEqual(stats['trials'], count)
                self.assertGreater(stats['new_first'], 0)
        with self.assertRaises(ValueError):
            compare(self.bank, self.labels, 81, [('kick', base)])

    def test_isolated_targets_are_not_in_training(self):
        from unittest.mock import patch
        base = np.zeros((15360, 2))
        with patch.object(overlap, 'prepare', wraps=overlap.prepare) as fitted:
            result = compare(self.bank, self.labels, 90, [('clean', base)])
        self.assertEqual({v for _, v in fitted.call_args.args[0]}, {60, 110})
        for family in ('tom', 'cymbal'):
            c = result['M35', 'clean', family]
            self.assertEqual(c['active_controls'], 0)
            self.assertEqual(c['delta_first'], c['trials'])

    def test_matched_secondary_voice(self):
        base = np.vstack((self.silence, self.mix(49)))
        saved = base.copy()
        result = compare(self.bank, self.labels, 90, [('crash', base)])
        c = result['M35', 'crash', 'cymbal']
        self.assertEqual(c['active_controls'], 1)
        self.assertGreater(c['delta_first'], c['new_first'])
        np.testing.assert_array_equal(base, saved)
