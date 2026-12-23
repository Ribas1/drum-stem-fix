import unittest
from probe import inspect
from test_probe import fixture
from timeline import Capture, tick


class Timeline(unittest.TestCase):
    def test_import_and_capture_match(self):
        for rate in (44100, 48000):
            marker = rate // 8
            report = inspect(fixture([0] * marker + [1200] + [0] * 36, rate=rate))
            for size in (64, 128, 512):
                job = Capture(-101, report.frames)
                found = []
                for i in range(0, report.frames, size):
                    n = min(size, report.frames - i)
                    offset = job.accept(i - 101, n)
                    if i <= marker < i + n:
                        found.append(offset + marker - i)
                self.assertEqual(found, [report.first_nonzero])
                self.assertEqual(job.finish(), (-101, report.frames - 101))

    def test_interruptions(self):
        for next_frame in (0, 3, 5, 8):
            job = Capture(0, 8)
            job.accept(0, 4)
            with self.assertRaises(ValueError):
                job.accept(next_frame, 4)
            with self.assertRaises(ValueError):
                job.finish()

    def test_partial_cancel_and_reuse(self):
        for amount in (2, 4):
            job = Capture(0, 4)
            job.accept(0, amount)
            if amount == 4:
                job.cancel()
            with self.assertRaises(ValueError):
                job.finish()
        job = Capture(0, 4)
        job.accept(0, 4)
        job.finish()
        with self.assertRaises(ValueError):
            job.finish()

    def test_tempo_change(self):
        tempo = [(0, 500000), (48000, 1000000)]
        self.assertEqual([tick(f, 48000, tempo) for f in (24000, 48000, 72000)],
                         [960, 1920, 2400])
        for bad in ([], [(1, 500000)], [(0, 0)], tempo + [(48000, 1)]):
            with self.assertRaises(ValueError):
                tick(0, 48000, bad)

    def test_fractional_tick_and_invalid_future_step(self):
        self.assertEqual(tick(44100, 44100, [(0, 500000), (12, 500000), (24, 500000)]), 1920)
        with self.assertRaises(ValueError):
            tick(0, 44100, [(0, 500000), (None, 1)])

    def test_overrun(self):
        job = Capture(7, 10)
        with self.assertRaises(ValueError):
            job.accept(7, 11)
        with self.assertRaises(ValueError):
            job.finish()
