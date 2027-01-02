import unittest,tempfile,struct
from pathlib import Path
import numpy as np
from . import known_performance as kp,adaptive_pipeline as ap,metal_observer as mo
from . import listening_metrics as lm,experiment,prepare_take


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(42).normal(0,.01,(96000,2)).astype('f')

    def test_exact(self):
        self.assertTrue(all(v==0 for v in lm.compare(self.x,self.x).values()))

    def test_pairwise_ties(self):
        r={'x':{'a':{'tone':1},'b':{'tone':0},'c':{'tone':2}}}
        self.assertEqual(lm.preferences(r,{'x':['a','b']}),{'tone':(2,2)})

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'data'
            prepare_take.write(f,self.x,self.x*.5)
            b=f.read_bytes()
            self.assertEqual(struct.unpack('<8sII',b[:16]),(b'STEM79LE',48000,len(self.x)))
            self.assertTrue(np.array_equal(np.frombuffer(b[16:],'<f4').reshape(-1,4)[:,2:],self.x*.5))
            with self.assertRaises(FileExistsError):prepare_take.write(f,self.x,self.x)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'one'
            report=ap.run(dest,self.x,self.x,self.x*0,[[100,49,92],[940,49,74]],native=True)
            self.assertTrue(report['passed'])
            self.assertTrue(np.array_equal(ap.read_audio(dest/'Adaptive.wav'),self.x))
            with self.assertRaises(FileExistsError):ap.run(dest,self.x,self.x,self.x,[])

    def test_pads(self):
        y,log=ap.adaptive_mix.adapt(self.x,self.x*.8,self.x*0,[[201,42,90]],[200])
        self.assertEqual(log,[])
        self.assertTrue(np.array_equal(y,self.x*.8))

    def test_counts(self):
        rows=kp.cases(123)
        self.assertEqual(rows,kp.cases(123))
        self.assertEqual(kp.summarize([kp.score(rows,rows,{})])['f1'],1)
        report=kp.score([[120,36,90]],[[119,36,90],[121,36,90]],{})
        self.assertEqual(report['kick'][:3],[1,2,1])

    def test_family(self):
        report=kp.score([[120,49,90]],[[119,51,90]],{49:'crash',51:'ride'})
        self.assertEqual(kp.summarize([report])['f1'],0)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):mo.calibrate({})
        with self.assertRaises(ValueError):ap.adaptive_mix.adapt(self.x,self.x[:-1],self.x,[])
        with self.assertRaises(ValueError):lm.compare(self.x,self.x[:-1])

    def test_no_voice_guess_from_silence(self):
        kit=mo.calibrate({49:{92:self.x},51:{92:self.x*.5}})
        r=[[120,36,92]]
        self.assertEqual(mo.propose(self.x*0,r,kit,{49:'crash',51:'ride'}),(r,[]))

    def test_controls(self):
        r=experiment.isolate(self.x,self.x,self.x,self.x*0,self.x)
        for x in r.values():self.assertTrue(np.allclose(x,self.x,atol=1e-6))
