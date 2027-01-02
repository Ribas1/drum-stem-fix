import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from .recovery_audit import verify, digest, layer_trace, paired


class EvidenceTests(unittest.TestCase):
    def test_change(self):
        with TemporaryDirectory() as d:
            f = Path(d)/'input'
            f.write_bytes(b'a')
            expected = {'input': digest(f)}
            verify(d,expected)
            f.write_bytes(b'b')
            with self.assertRaises(ValueError):
                verify(d,expected)

    def test_layers_and_gaps(self):
        self.assertEqual(layer_trace([(105,22,92),(107,33,85),(109,36,90)],
                                     [100,300],{22,33}), [[22,33],[]])

    def test_overlapping(self):
        with self.assertRaises(ValueError):
            layer_trace([], [0,90], set())

    def test_direction(self):
        self.assertEqual(paired(dict(x=[0,1]),dict(x=[2,2]),dict(x=[0,2])), {'x':-1.0})

    def test_invalid(self):
        for v in ([float('nan')], [1,2], []):
            with self.assertRaises(ValueError):
                paired(dict(x=[0]),dict(x=[1]),dict(x=v))
