import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.signal import butter,sosfilt
from .phrase_audio import process,describe,errors,spans
from .pipeline import phrase_audio


class PhraseAudio(unittest.TestCase):
    def setUp(self):
        self.times = [400,800,1200,1600,2000]
        self.rows = [(t,49,v) for t,v in zip(self.times,[100,80,95,115,85])]
        self.groups = [dict(times=self.times,old=[],new=[])]
        self.source = np.zeros((120000,2),'f')
        noise = np.random.default_rng(33).normal(0,.02,(14400,2))
        for t,_,v in self.rows:
            self.source[t*48:t*48+14400] = noise*(v/100)*np.exp(-np.arange(14400)[:,None]/6000)
        self.zero = self.source*0
        self.base = self.source.copy()
        # The MIDI stays on the same crash, but the fourth strike gets darker.
        sl = slice(1600*48,1900*48)
        self.base[sl] = sosfilt(butter(1,8200,fs=48000,output='sos'),self.source[sl],axis=0)

    def test_unchanged_note_still_checked(self):
        b,log,_ = process(self.source,self.base,self.zero,self.rows,self.groups)
        ref,a,y = [describe(x,self.times) for x in (self.source,self.base,b)]
        self.assertIn(1600,log[0]['flags'])
        self.assertLess(abs(y[3,0]-ref[3,0]),abs(a[3,0]-ref[3,0]))
        self.assertLess(errors(ref,y)[1][0],errors(ref,a)[1][0])
        self.assertEqual(y[:,1].argmax(),3)

    def test_no_copy(self):
        y,_,_ = process(self.source,self.zero,self.zero,self.rows,self.groups)
        np.testing.assert_array_equal(y,self.zero)

    def test_review_lock(self):
        cases = [dict(start=1500,end=1900,name='reviewed')]
        _,_,checks = process(self.source,self.base,self.zero,self.rows,self.groups,cases)
        self.assertTrue(checks[0]['unchanged'])

    def test_overlapping(self):
        self.assertEqual(spans([dict(times=[400,800]),dict(times=[1000,1500])],120000),
                         [(320,1860,[400,800,1000,1500])])

    def test_exact_match(self):
        y,_,_ = process(self.source,self.source,self.zero,self.rows,self.groups)
        np.testing.assert_array_equal(y,self.source)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'result'
            rows = phrase_audio(out,self.source,self.base,self.zero,self.rows,self.groups)
            self.assertEqual(rows,self.rows)
            self.assertTrue((out/'audit.json').exists())
