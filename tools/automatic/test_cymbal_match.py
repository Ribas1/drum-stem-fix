import unittest
import numpy as np
from .cymbal_match import analyse, calibrate, select


class Matching(unittest.TestCase):
    def setUp(self):
        def voice(hz):
            t = np.arange(24000)/48000
            y = .05*np.sin(2*np.pi*hz*t)*np.exp(-5*t)
            return np.stack([y,y*.8],axis=1).astype('f')
        self.old,self.new = voice(4000),voice(9600)
        self.bank = calibrate({(49,90):self.old,(57,90):self.new,
                               (36,90):voice(100)}, {49:'crash',57:'crash',36:'shell'})
        self.x = np.pad(self.new,((9600,0),(0,0)))
        self.y = np.pad(self.old,((9600,0),(0,0)))
        self.rows = [(200,49,90)]
        self.layers = {(200,49):self.old}
        self.analysis = analyse(self.x,self.x,self.rows,self.bank)

    def test_select_and_retain_timing(self):
        out,rows,log = select(self.x,self.y,self.rows,self.layers,self.bank,self.analysis)
        self.assertEqual(rows,[(200,57,90)])
        self.assertLess(log[0]['after'],log[0]['before'])
        np.testing.assert_array_equal(out[:9600],self.y[:9600])
        np.testing.assert_array_equal(self.y[9600:],self.old)

    def test_preserve(self):
        for layers,pads in [({},[]),(self.layers,[300])]:
            out,rows,log = select(self.x,self.y,self.rows,layers,self.bank,self.analysis,pads)
            self.assertEqual(log,[])
            self.assertEqual(rows,self.rows)
            np.testing.assert_array_equal(out,self.y)

    def test_disagree(self):
        a = analyse(self.x,self.y,self.rows,self.bank)
        self.assertEqual(select(self.x,self.y,self.rows,self.layers,self.bank,a)[1],self.rows)

    def test_mask_and_anchors(self):
        x = np.tile(self.x,(4,1))
        rows = [(200+700*i,49,90) for i in range(4)]
        rows.append((200,36,90))
        x[9600:33600] += self.bank[36,90][2]
        r = analyse(x,x,rows,self.bank)
        self.assertEqual(r[0]['choices'][0]['note'],57)
        self.assertEqual(r[0]['peers'],3)

    def test_avoid_two_hats(self):
        a = self.analysis[0]['choices']
        a[0]['family'] = 'open hat'
        a.append(dict(note=42,family='closed hat',score=0))
        rows = [(200,42,90),*self.rows]
        self.assertEqual(select(self.x,self.y,rows,self.layers,self.bank,self.analysis)[1],rows)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            calibrate({(49,90):self.old*0},{49:'crash'})
        with self.assertRaises(ValueError):
            analyse(self.x,self.y[:-1],self.rows,self.bank)

    def test_driver(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from . import pipeline
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'trial'
            def bounce(path,rows):
                return {'cymbal_buses':dict(mix=self.y,hats=self.y*0,crashes=[],
                                             post_gain_layers=self.layers,reference=self.x)}
            with patch.object(pipeline,'measure',return_value=(None,{})), \
                 patch.object(pipeline,'refine',return_value=(self.rows,[])), \
                 patch.object(pipeline,'read_audio',return_value=self.x):
                rows = pipeline.run(tmp,dest,lambda *_:None,lambda *_:None,bounce,
                                    lambda *_:self.rows,crash_notes=None,cymbal_bank=self.bank)
            self.assertEqual(rows,[(200,57,90)])
            self.assertEqual(json.loads((dest/'events.json').read_text()),[[200,57,90]])
            self.assertTrue((dest/'Balanced-Drums.wav').exists())
