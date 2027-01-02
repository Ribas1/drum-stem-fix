import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import cymbal_phrases as cp,phrase_pipeline as pp


class PhraseTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(16)
        self.sample=self.rng.normal(0,.01,(24000,2)).astype('f')
        self.rows=[(200,49,100)]
        self.kit={49:{100:self.sample}}
        self.x=np.zeros((96000,2),dtype='f')
        self.labels={49:'crash'}

    def test_texture_can_outlast_sample(self):
        a=cp._texture(self.sample,75000)
        self.assertEqual(a.shape,(75000,2))
        self.assertGreater(np.std(a[-2000:]),.1)
        self.assertTrue(np.array_equal(a,cp._texture(self.sample,75000)))

    def test_ignore_kit_attack(self):
        other=self.sample.copy()
        other[:4000]=1
        self.assertTrue(np.array_equal(cp._texture(self.sample,45000),cp._texture(other,45000)))

    def test_gap_requires_source_energy(self):
        self.assertFalse(list(cp._gaps(np.full(70,-85.),np.full(70,-110.))))
        self.assertFalse(list(cp._gaps(np.full(70,-40.),np.full(70,-40.))))

    def test_short_gap(self):
        a=np.full(80,-41.)
        b=a.copy()
        b[31:40]-=13
        self.assertEqual(len(list(cp._gaps(a,b))),1)

    def test_no_events_no_insertions(self):
        x=self.rng.normal(0,.01,self.x.shape).astype('f')
        y,r,h=cp.refine(x,self.x,[],self.kit,self.labels)
        self.assertTrue(np.array_equal(y,self.x))
        self.assertEqual((r,h),([],[]))

    def test_silence_and_pad(self):
        b=self.x.copy()
        x=self.rng.normal(0,.01,b.shape).astype('f')
        b[:24000]=x[:24000]
        y,r,h=cp.refine(x,b,self.rows,self.kit,self.labels,[200])
        self.assertTrue(np.array_equal(y,b))
        self.assertEqual(r,self.rows)

    def test_repeated_voice_without_boundary(self):
        metal=[(200+350*i,49,100)for i in range(10)]
        x=self.rng.normal(0,.02,(192000,2)).astype('f')
        self.assertFalse(list(cp._boundaries(x,metal,self.labels)))
        x[:75000]*=.1
        self.assertEqual(next(cp._boundaries(x,metal,self.labels)),metal[:4])

    def test_sample_validation(self):
        self.sample[200,1]=np.nan
        with self.assertRaises(ValueError):
            cp.refine(self.x,self.x,self.rows,self.kit,self.labels)

    def test_missing_reference(self):
        with TemporaryDirectory() as d:
            q=Path(d)/'q'
            result=pp.run(q,self.x,self.x,[],[],{},self.labels)
            self.assertEqual(result['status'],'incomplete')
            self.assertFalse(result['ready_for_listening'])

    def test_native(self):
        with TemporaryDirectory() as d:
            q=Path(d)/'q'
            result=pp.run(q,self.x,self.x,[],[],{},self.labels,
                          approved=(self.x,[],'test'),native=True)
            self.assertTrue(result['passed'])
            self.assertEqual((q/'Trial.sfr').stat().st_size,16+16*len(self.x))
