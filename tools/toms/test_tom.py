"""Signal tests use synthetic decaying bursts, with no external media."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from tom import recognize, spectrum, search


class TomTests(unittest.TestCase):
    def features(self, samples, rate=8000):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'signal.wav'
            wavfile.write(path, rate, samples.astype('float32'))
            return spectrum(path)

    def test_two_pitches_with_centered_transients(self):
        sr = 8000
        data = np.zeros((sr * 18, 2))
        rows = []
        time = np.arange(sr // 4) / sr
        for i, note in enumerate((43, 47)):
            for j in range(4):
                ms = 1000 + i * 1200 + j * 4000
                start = ms * 8
                side = np.sin(2*np.pi*(95 + i*55)*time) * np.exp(-time*23)
                center = 3*np.sin(2*np.pi*60*time) * np.exp(-time*30)
                data[start:start+len(time)] = np.column_stack((center+side, center-side))
                rows.append((ms, 36, 100))
                if j != 3:
                    rows.append((ms, note, 100))
        spec = self.features(data)
        profiles, hits = recognize(spec, rows)
        self.assertEqual([h['note'] for h in hits], [43, 47])
        for h, t in zip(hits, [13000, 14200]):
            self.assertLessEqual(abs(h['ms']-t), 40)
        self.assertFalse(search(spec, profiles, rows+[(13000, 43, 100), (14200, 47, 100)]))
        self.assertFalse(search(self.features(np.zeros_like(data)), profiles))

    def test_no_calibration_or_no_side_signal(self):
        spec = self.features(np.ones((44100, 2)), 44100)
        self.assertEqual(recognize(spec, []), ({}, []))
        self.assertEqual(recognize(spec, [(t, 47, 100) for t in (100, 400, 700)]), ({}, []))

    def test_invalid_input(self):
        for x in (np.zeros(8000), np.full((8000, 2), np.nan)):
            with self.assertRaises(ValueError):
                self.features(x)


if __name__ == '__main__':
    unittest.main()
