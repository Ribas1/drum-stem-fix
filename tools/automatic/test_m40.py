import json
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

from . import calibration, phrase_guard, strike_benchmark as bench, strikes, three_song_qa as qa


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank, cls.labels, sample = bench.synthetic(7204)
        cls.model = calibration.prepare(bank, cls.labels)
        cls.clip = np.zeros((15360, 2))
        for t, n in [(0, 38), (0, 49), (0, 42), (57, 49)]:
            bench._add(cls.clip, sample(n), t, 1.)

    def test_existing_candidates_only(self):
        old = calibration.tom_guard.detect(self.model[0], self.clip)
        new = calibration.detect(self.model, self.clip)
        self.assertEqual([h[:2] for h in old], [h[:2] for h in new])
        self.assertTrue(all(np.isfinite(v) for _, _, v in new))
        self.assertEqual(calibration.detect(self.model, self.clip*0), [])

    def test_simultaneous_and_repeat(self):
        hits = [(t, k) for t, k, v in calibration.detect(self.model, self.clip) if v > .30]
        truth = [(0, 'crash'), (0, 'closed hat'), (57, 'crash')]
        self.assertEqual(len(bench._matches(truth, hits, 12)), 3)

    def test_gain_invariance(self):
        a = calibration.detect(self.model, self.clip)
        b = calibration.detect(self.model, .015*self.clip)
        self.assertEqual([r[:2] for r in a], [r[:2] for r in b])
        np.testing.assert_allclose([r[2] for r in a], [r[2] for r in b])

    def test_learn_assigns_each_truth_once(self):
        hits = [(0, 'tom-41', .8), (0, 'tom-45', .7), (0, 'ride', .9)]
        quiet = [(5, key, .04) for _, key, _ in hits]
        rows = [('pair', 0, [r[:2] for r in hits], quiet+hits, np.ones(28), np.ones(28))]
        weights = calibration.learn(rows*5)
        scores = calibration.rank(weights, quiet+hits, np.ones(28), np.ones(28))
        self.assertGreater(min(r[2] for r in scores[3:]), max(r[2] for r in scores[:3]))

    def test_late_window_needs_corroboration(self):
        audio = np.zeros((48000, 2))
        rows = [(300, 38, 90)]
        edge = [(80, 'crash', .88)]
        for evidence, expected in [([], []), ([(32, 'ride', .9)], []),
                                   ([(33, 'crash', .7)], [(380, 'crash', .88)])]:
            with patch.object(calibration, 'detect', side_effect=[edge, evidence]):
                hits, _ = calibration.review(audio, rows, self.labels, self.model)
                self.assertEqual(hits, expected)

    def test_preserve_reviewed(self):
        rows = [(160, 38, 99)]
        before = self.clip.copy()
        hits, skipped = strikes.review(self.clip, rows, self.labels, self.model,
                                      protected=[(120, 260)], detector=calibration.detect)
        self.assertEqual((hits, skipped), ([], []))
        np.testing.assert_array_equal(self.clip, before)
        self.assertEqual(rows, [(160, 38, 99)])


class PhraseTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0, .01, (7*48000, 2))
        self.labels = {49: 'crash', 52: 'China', 42: 'closed hat'}
        self.rows = [(400+769*i, 52 if i == 4 else 49, 90) for i in range(8)]

    def test_consistent_78_bpm(self):
        self.assertEqual(phrase_guard.suggest(self.x, self.rows, self.labels),
                         [(3476, 52, 49, 90)])

    def test_change_in_source(self):
        t = 3476*48
        self.x[t:t+8640] = np.sin(np.arange(8640)[:, None]*.8)
        self.assertFalse(phrase_guard.suggest(self.x, self.rows, self.labels))

    def test_keep_layers_and_locks(self):
        self.assertFalse(phrase_guard.suggest(self.x, self.rows, self.labels, [(3400, 3500)]))
        self.assertFalse(phrase_guard.suggest(self.x, self.rows+[(3478, 42, 75)], self.labels))
        self.assertFalse(phrase_guard.suggest(self.x*0, self.rows, self.labels))


class BounceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(3).normal(0, .01, (48000, 2)).astype('f')
        self.rows = [(250, 36, 90), (283, 36, 93), (480, 42, 60), (730, 45, 99)]
        self.cases = [dict(name='pad intro', start=0, end=200),
                      dict(name='rapid kicks', start=220, end=420),
                      dict(name='quiet hats', start=440, end=650)]

    def check_render(self, y, draft):
        return qa.check(self.x, self.x, y, self.rows, draft, self.cases, {42: 'closed hat'})

    def test_pad_and_rapid_kicks(self):
        for draft in (self.rows+[(30, 38, 80)], self.rows[1:], self.rows[:2]+self.rows[3:]):
            self.assertFalse(self.check_render(self.x, draft)['passed'])

    def test_locked_audio_and_tail(self):
        for offset in (50, 500):
            y = self.x.copy()
            y[offset*48] += .0001
            self.assertFalse(self.check_render(y, self.rows)['passed'])
        y = self.x.copy()
        y[-4800:] = 0
        self.assertEqual(self.check_render(y, self.rows)['dropout_ms'], [900])

    def test_clip_and_truncation(self):
        y = self.x.copy()
        y[-1] = 1.01
        self.assertFalse(self.check_render(y, self.rows)['passed'])
        with self.assertRaises(ValueError):
            self.check_render(y[:-1], self.rows)

    def test_three_files_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'events.json').write_text(json.dumps(self.rows))
            manifest = root/'manifest.json'
            songs = []
            for i in range(1, 4):
                name = str(i)+'.wav'
                wavfile.write(root/name, 48000, self.x*i)
                songs.append(dict(id=i, source=name, baseline=name, trial=name,
                                  baseline_events='events.json', events='events.json',
                                  labels={'42': 'closed hat'}, cases=self.cases))
            manifest.write_text(json.dumps(dict(songs=songs)))
            reports = qa.run(manifest)
            self.assertEqual(len(reports), 3)
            self.assertTrue(all(r['passed'] and r['identical_audio'] for r in reports.values()))
            json.dumps(reports, allow_nan=False)
            wavfile.write(root/'hit.wav', 48000, self.x[:7680])
            songs[0]['bank'] = [[42, 90, 'hit.wav']]
            manifest.write_text(json.dumps(dict(songs=songs)))
            integrated = qa.run(manifest)
            self.assertIn('proposals', integrated[1])
            json.dumps(integrated, allow_nan=False)
            del songs[0]['bank']
            for bad in (songs[:2], songs+[songs[0]], [*songs[:2], dict(songs[2], source='1.wav')]):
                manifest.write_text(json.dumps(dict(songs=bad)))
                with self.assertRaises(ValueError):
                    qa.run(manifest)
