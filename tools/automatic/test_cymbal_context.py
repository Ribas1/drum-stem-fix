import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from . import cymbal_context as ctx, pipeline
from .cymbal_match import calibrate


class Context(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000,2),'f')
        rng = np.random.default_rng(10)
        time = np.arange(24000)[:,None]/48000
        self.hit = (.035*rng.normal(size=(24000,2))*np.exp(-5*time)).astype('f')
        self.x[9600:33600] += self.hit
        self.bank = calibrate({(49,92):self.hit},{49:'crash'})

    def test_strike_and_tail(self):
        p = ctx.frames(self.x)
        hits = ctx.identify(p,p,[(350,49,92)],ctx.dictionary(self.bank),self.x)
        self.assertEqual(len(hits),2)
        self.assertLess(abs(hits[0]['ms']-200),25)
        self.assertEqual(hits[0]['family'],'crash')
        self.assertEqual(hits[1]['state'],'no clear attack')

    def test_repeated(self):
        self.x[17760:41760] += self.hit
        p = ctx.frames(self.x)
        rows = ctx.identify(p,p,[],ctx.dictionary(self.bank),self.x)
        self.assertTrue(any(abs(r['ms']-370)<25 for r in rows))

    def test_clean_veto(self):
        p = ctx.frames(self.x)
        self.assertEqual(ctx.strikes(p,p*0),[])

    def test_swell(self):
        x = self.x.copy()
        x[9600:33600] *= np.linspace(0,1,24000)[:,None]
        p = ctx.frames(x)
        self.assertFalse(ctx.strikes(p,p))
        phase,*_ = ctx.context(p,p,[],[])
        self.assertIn(2,phase)

    def test_pad_and_silence(self):
        p = ctx.frames(self.x)
        out,_ = ctx.preserve(self.x,self.x*0,p,p,[],[],[200])
        np.testing.assert_array_equal(out[:20000],0)
        out,_ = ctx.preserve(self.x*0,self.x,p*0,p*0,[],[])
        np.testing.assert_array_equal(out,self.x)

    def test_driver_preserves_draft(self):
        rows = [(200,49,92)]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'trial'
            def bounce(path,events):
                return {'cymbal_buses':dict(mix=self.x*0,hats=self.x*0,crashes=[])}
            with patch.object(pipeline,'measure',return_value=(None,{})), \
                 patch.object(pipeline,'refine',return_value=(rows,[])), \
                 patch.object(pipeline,'read_audio',return_value=self.x):
                result = pipeline.run(tmp,dest,lambda *_:None,lambda *_:None,bounce,
                                      lambda *_:rows,crash_notes=None,cymbal_bank=self.bank,
                                      source_cymbals=True)
            self.assertEqual(rows,result)
            self.assertTrue(json.loads((dest/'cymbal-context.json').read_text()))
            self.assertTrue((dest/'Balanced-Drums.wav').exists())
            self.assertFalse((dest/'cymbal-selection.json').exists())
