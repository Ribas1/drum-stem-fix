import io
import unittest
import wave
from probe import inspect


def fixture(samples, width=2, channels=1, rate=44100):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((channels, width, rate, 0, "NONE", ""))
        w.writeframes(b"".join(v.to_bytes(width, "little", signed=True) for v in samples))
    buf.seek(0)
    return buf


class Probe(unittest.TestCase):
    def test_silence(self):
        r = inspect(fixture([0] * 100))
        self.assertEqual((r.peak, r.rms_dbfs, r.first_nonzero), (0, None, None))

    def test_stereo_frame_across_blocks(self):
        r = inspect(fixture([0] * 8193 + [-8388608], 3, 2, 48000))
        self.assertEqual((r.frames, r.first_nonzero, r.peak), (4097, 4096, 1))

    def test_opposite_polarity(self):
        self.assertAlmostEqual(inspect(fixture([16384, -16384], channels=2)).rms_dbfs,
                               -6.0206, places=4)

    def test_invalid(self):
        for buf in (fixture([]), fixture([1], rate=8000), fixture([1], 1),
                    fixture([1, 2, 3], channels=2),
                    io.BytesIO(fixture([1, 2]).getvalue()[:-1])):
            with self.assertRaises((ValueError, wave.Error, EOFError)):
                inspect(buf)
