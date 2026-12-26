import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from scipy.io import wavfile
import numpy as np
from refinement.validate import verify_audio


class Validation(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.paths = [Path(folder.name)/f'{i}.wav' for i in range(4)]
        self.data = np.zeros((4, 4000, 2), dtype=np.int16)
        self.data[2,990:1010] = 100
        self.data[3,990:1010] = 50

    def check(self, spans):
        for p,a in zip(self.paths,self.data):
            wavfile.write(p,1000,a)
        return verify_audio(self.paths[:2],self.paths[2:],spans,.5)

    def test_across_block_boundary(self):
        self.assertEqual(self.check([(990,1010)]),4)

    def test_unrelated_change(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            self.check([(995,1010)])

    def test_accompaniment(self):
        self.data[3,1000] = 100
        with self.assertRaisesRegex(ValueError,'mix delta'):
            self.check([(990,1010)])

    def test_empty_edit(self):
        with self.assertRaisesRegex(ValueError,'Unchanged'):
            self.check([(990,1010),(2000,3000)])

    def test_full_scale(self):
        self.data[2,995] = -32768
        with self.assertRaisesRegex(ValueError,'Full-scale'):
            self.check([(990,1010)])
