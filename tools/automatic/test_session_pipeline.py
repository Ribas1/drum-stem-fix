import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import session_pipeline as sp, cymbal_finish as cf, recording_audit as ra


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((96000,2),dtype='f')
        self.rows=[(200,49,100)]
        self.labels={49:'crash'}

    def test_no_evidence(self):
        self.assertIsNone(cf._decay(np.full(200,-80.),np.full(200,-95.)))
        self.assertIsNone(cf._decay(np.full(200,-30.),np.full(200,-30.)))

    def test_variable_length(self):
        for end in (100,170,290):
            level=np.linspace(-30,-60,end)
            test=level.copy()
            test[50:]-=20
            start,stop=cf._decay(level,test)
            self.assertLess(start,50)
            self.assertEqual(end,stop)

    def test_new_attack(self):
        x=np.linspace(-30,-55,200)
        x[145:]+=20
        self.assertLess(cf._decay(x,x-15)[1],150)

    def test_no_midi_mutation(self):
        y,log=cf.refine(self.x,self.x,self.rows,{},self.labels)
        self.assertTrue(np.array_equal(y,self.x))
        self.assertEqual(self.rows,[(200,49,100)])
        self.assertEqual(log,[])

    def test_pad(self):
        self.assertFalse(list(cf._windows(self.rows,self.labels,2000,[200])))

    def test_next_hit(self):
        rw=self.rows+[(941,36,110)]
        self.assertEqual(list(cf._windows(rw,self.labels,2000,[]))[0][3],941)

    def test_layer_preserved(self):
        self.assertFalse(list(cf._windows(self.rows+[(215,49,90)],self.labels,2000,[])))

    def test_gap_report(self):
        src=self.x.copy()
        src[48000:72000]=np.random.default_rng(10).normal(0,.01,(24000,2))
        info=ra.investigate(ra.inspect(src,self.x,[],[1100]),[],[(1110,49,80)])
        self.assertEqual(info['regions'][0]['kind'],'under')
        self.assertEqual(info['attacks'][0]['context_check'],'draft only')
        self.assertEqual(ra.inspect(self.x,src,[])['regions'][0]['kind'],'over')

    def test_unapproved(self):
        with TemporaryDirectory() as d:
            result=sp.run(Path(d)/'q',self.x,self.x,[],[],{},self.labels,reconciled=True)
            self.assertEqual(result['status'],'incomplete')
            self.assertFalse(result['ready_for_listening'])

    def test_no_reference_leak(self):
        with TemporaryDirectory() as d:
            ref=self.x.copy()
            ref[0]=.1
            q=Path(d)/'out'
            result=sp.run(q,self.x,self.x,[],[],{},self.labels,
                          reconciled=True,approved=(ref,[],'other'))
            from .pipeline import read_audio
            self.assertTrue(np.array_equal(read_audio(q/'Candidate.wav'),self.x))

    def test_native(self):
        with TemporaryDirectory() as d:
            q=Path(d)/'out'
            result=sp.run(q,self.x,self.x,[],[],{},self.labels,reconciled=True,
                          native=True,approved=(self.x.copy(),[],'reference'))
            self.assertTrue(result['passed'])
            self.assertEqual((q/'Trial.sfr').stat().st_size,16+16*len(self.x))
