import unittest
import tempfile
from pathlib import Path
import numpy as np
from .cymbal_audit import propose, verify, apply
from .pipeline import refine_cymbals


class Audit(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros((96000,2),'f')
        noise = np.random.default_rng(77).normal(0,.035,(19200,2))
        self.hit = (noise*np.exp(-np.arange(19200)[:,None]/6000)).astype('f')
        self.source = self.zero.copy()
        self.source[24000:43200] = self.hit
        self.bank = {(52,94):('China',None,self.hit)}
        self.rows = [(500,38,95)]

    def test_coincident(self):
        edits = propose(self.source,self.zero,self.zero,self.rows,self.bank)
        self.assertEqual(len(edits),1)
        self.assertTrue(edits[0]['shell'])
        self.assertEqual(apply(self.rows,edits),self.rows+[(500,52,94)])
        audio,rows,log = verify(self.source,self.zero,self.source,self.rows,edits)
        self.assertTrue(log[0]['accepted'])
        self.assertEqual(rows[0],self.rows[0])
        np.testing.assert_array_equal(audio[:24000],self.zero[:24000])
        np.testing.assert_array_equal(audio[45120:],self.zero[45120:])

    def test_protect(self):
        self.assertFalse(propose(self.source,self.zero,self.zero,self.rows,self.bank,1,[500]))
        self.assertFalse(propose(self.source,self.source,self.source,self.rows,self.bank))

    def test_tail(self):
        bed = np.random.default_rng(8).normal(0,.002,self.zero.shape).astype('f')
        rows = self.rows+[(500,52,94)]
        edits = propose(bed,bed+self.source,self.zero,rows,self.bank)
        self.assertEqual([r['kind'] for r in edits],['tail'])
        self.assertEqual(verify(bed,bed+self.source,bed,rows,edits)[1],self.rows)

    def test_veto(self):
        edits = propose(self.source,self.zero,self.zero,self.rows,self.bank)
        audio,rows,log = verify(self.source,self.source,self.zero,self.rows,edits)
        self.assertFalse(log[0]['accepted'])
        self.assertEqual(rows,self.rows)
        np.testing.assert_array_equal(audio,self.source)
        with self.assertRaises(ValueError):
            verify(self.source,self.source,self.zero,self.rows,edits*2)

    def test_velocity(self):
        rows = self.rows+[(500,52,70)]
        edits = propose(self.source,self.source*.5,self.zero,rows,self.bank)
        self.assertEqual(edits[0]['kind'],'accent')
        self.assertGreater(edits[0]['new'][2],70)

    def test_articulation(self):
        bank = dict(self.bank)
        bank[49,94] = ('crash',None,self.hit*np.exp(-np.arange(19200)[:,None]/1600))
        edits = propose(self.source,self.source,self.zero,self.rows+[(500,49,94)],bank)
        self.assertEqual(edits[0]['new'],(500,52,94))

    def test_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = refine_cymbals(out,self.zero,self.zero,self.zero,self.rows,self.bank,
                                   lambda _: self.fail('unexpected bounce'))
            self.assertEqual(rows,self.rows)
            self.assertTrue((out/'Matched.wav').exists())

    def test_swell(self):
        gradual = np.random.default_rng(42).normal(0,.001,self.zero.shape)
        gradual *= np.linspace(.7,1.3,len(gradual))[:,None]
        suggestion = dict(kind='add',ms=500,old=None,new=(500,52,94))
        audio,rows,log = verify(gradual,self.zero,gradual,self.rows,[suggestion])
        self.assertGreater(log[0]['benefit'],0)
        self.assertFalse(log[0]['accepted'])
        self.assertEqual(rows,self.rows)

    def test_independent_level_veto(self):
        from unittest.mock import patch
        edits = propose(self.source,self.zero,self.zero,self.rows,self.bank)
        with patch(verify.__module__+"._level_error",return_value=-.1):
            audio,rows,log = verify(self.source,self.zero,self.source,self.rows,edits)
            self.assertFalse(log[0]['accepted'])

    def test_masked_hat(self):
        bed = np.random.default_rng(99).normal(0,.01,self.zero.shape)
        proposed = dict(kind='voice',ms=500,old=(500,42,90),new=(500,46,90),masked=True)
        rows = self.rows+[(500,42,90)]
        _,final,log = verify(bed,self.zero,bed,rows,[proposed])
        self.assertFalse(log[0]['accepted'])
        self.assertEqual(final,rows)
        _,final,log = verify(self.source,self.zero,self.source,rows,[proposed])
        self.assertTrue(log[0]['accepted'])
