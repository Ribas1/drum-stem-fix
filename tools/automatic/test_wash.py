import unittest

import numpy as np

from . import instrument_audit as audit
from . import overlap, overlap_check, wash


class WashTests(unittest.TestCase):
    def setUp(self):
        time = np.arange(7680) / 48000
        self.labels = {42: 'closed hat', 49: 'crash', 52: 'China'}
        self.bank = {}
        for note, freq in [(36, 63), (38, 210), (41, 90), (45, 114), (47, 150),
                           (42, 10500), (49, 5500), (52, 7400)]:
            for layer in (60, 90, 110):
                x = np.sin(2 * np.pi * freq * time)
                if note in (36, 38):
                    x += .3 * np.sin(2 * np.pi * 4100 * time) * np.exp(-50 * time)
                x *= np.exp(-time * (45 if note == 42 else layer / 10))
                self.bank[note, layer] = (None, None, np.column_stack((x, .8*x)))
        self.models = wash.prepare(self.bank, self.labels)

    def mix(self, *notes):
        return sum(self.bank[n, 90][2] for n in notes)

    def test_projected_tail(self):
        base = np.ones((16, 2))
        series = base * .9 ** np.arange(16)[:, None, None]
        np.testing.assert_allclose(wash._tail(series[:8]), series[8:])
        series[7] += 10  # early next hit
        np.testing.assert_allclose(wash._tail(series[:8]), series[8:])

    def test_quiet_strike_and_tail(self):
        tail = self.mix(49)
        x = np.vstack([tail, tail * np.exp(-.16 * 9)])
        scores, _ = wash.recognize(self.models, x)
        self.assertLess(scores['crash'], .01)
        x[7680:] += .25 * self.mix(52)
        scores, _ = wash.recognize(self.models, x)
        self.assertGreater(scores['China'], .15)
        self.assertLess(scores['crash'], .05)

    def test_simultaneous_shells_and_cymbals(self):
        x = np.zeros((15360, 2))
        x[7680:] = self.mix(36, 38, 45, 47)
        scores, _ = wash.recognize(self.models, x)
        self.assertLess(max(scores[k] for k in self.labels.values()), .15)
        x[7680:] += .5 * self.mix(49, 52)
        scores, residual = wash.recognize(self.models, x)
        self.assertTrue(np.isfinite(residual))
        for key in ('kick', 'snare', 'tom-45', 'tom-47', 'crash', 'China'):
            self.assertGreater(scores[key], .15, key)
        self.assertLess(scores['closed hat'], .05)

    def test_tom_scores_and_mapped_events_unchanged(self):
        x = np.zeros((48000, 2))
        rows = [(200, 41, 90), (265, 45, 90), (326, 47, 90), (326, 49, 90)]
        for t, n, _ in rows:
            x[t*48:t*48+7680] += self.mix(n)
        before = x.copy()
        old = audit.scan(x, rows, self.labels, overlap.prepare(self.bank, self.labels),
                         overlap.recognize)
        new = audit.scan(x, rows, self.labels, self.models, wash.recognize)
        def events(report):
            return [(r['ms'], r['mapped'], r['extra'],
                     {k: v for k, v in r['scores'].items() if k.startswith('tom-')})
                    for r in report]
        self.assertEqual(events(old), events(new))
        np.testing.assert_array_equal(x, before)

    def test_holdout_opt_in_and_short_hat(self):
        base = np.zeros((15360, 2))
        base[7680:] = self.mix(42)
        saved = base.copy()
        scores, _ = wash.recognize(self.models, base)
        self.assertGreater(scores['closed hat'], .5)
        results = overlap_check.compare(self.bank, self.labels, 90, [('hat', base)],
                                        include_wash=True)
        for version in ('M34', 'M35', 'M36'):
            self.assertEqual(results[version, 'hat', 'tom']['trials'], 27)
            self.assertEqual(results[version, 'hat', 'cymbal']['controls'], 1)
        np.testing.assert_array_equal(base, saved)

    def test_silence_and_bad_inputs(self):
        x = np.zeros((15360, 2))
        self.assertEqual(wash.recognize(self.models, x), ({}, 0.))
        with self.assertRaises(ValueError):
            wash.recognize(([], []), x)
        with self.assertRaises(ValueError):
            wash.recognize(self.models, x[:-1])
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            wash.recognize(self.models, x)

    def test_reference_aliases_and_velocity_reuse(self):
        x = self.mix(49)
        samples = {(49, 90): (None, None, x),
                   (49, 110): (None, None, .8*x),
                   (57, 90): (None, None, -x),
                   (52, 90): (None, None, self.mix(52))}
        matches = overlap_check.reference_matches(samples)
        self.assertEqual(len(matches), 3)
        self.assertTrue(all(abs(score) > .9999 for a, b, score in matches))
        self.assertEqual(overlap_check.reference_matches({}), [])
        with self.assertRaises(ValueError):
            overlap_check.reference_matches(samples, minimum=0)

    def test_low_only_and_high_only(self):
        for note, key in [(41, 'tom-41'), (49, 'crash')]:
            model = wash.prepare({(note, 90): self.bank[note, 90]}, self.labels)
            x = np.zeros((15360, 2))
            x[7680:] = self.mix(note)
            scores, _ = wash.recognize(model, x)
            self.assertGreater(scores[key], .5)
