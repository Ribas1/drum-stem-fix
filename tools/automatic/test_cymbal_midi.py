import unittest
import numpy as np
from .cymbal_context import frames
from .cymbal_match import calibrate
from .cymbal_midi import weak,refit,retain,compare


class Midi(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = np.zeros((48000,2),'f')
        self.hit = (.03*rng.normal(size=(19200,2))*np.exp(-np.arange(19200)[:,None]/6000)).astype('f')
        self.x[9600:28800] = self.hit
        self.bank = calibrate({(49,92):self.hit,(42,80):self.hit*.2},
                              {49:'crash',42:'closed hat'})
        self.rows = [(200,42,80)]
        self.edits = [dict(ms=200,old=self.rows,new=[(200,49,92)])]

    def test_validate(self):
        for a,b,keep in [(self.x*.2,self.x,True),(self.x,self.x*.2,False)]:
            rows,report = retain(self.x,self.x,a,b,self.rows,self.edits)
            self.assertEqual(report[0]['keep'],keep)
            self.assertEqual(rows,self.edits[0]['new'] if keep else self.rows)

    def test_views(self):
        p = frames(self.x)
        self.assertTrue(weak(p,p))
        self.assertFalse(weak(p,p*0))

    def test_protected(self):
        p = frames(self.x)
        rows,edits = refit(p,p,self.rows,[],self.bank,protected=[200])
        self.assertEqual(rows,self.rows)
        self.assertEqual(edits,[])

    def test_family(self):
        p = frames(self.x)
        evidence = [dict(state='strike',ms=200,confident=True,shell=False,lift=8,family='crash')]
        rows,edits = refit(p,p,self.rows,evidence,self.bank)
        self.assertEqual(rows,[(200,49,92)])

    def test_compare(self):
        scores = compare(self.x,dict(a=self.x,b=self.x*.5))
        self.assertEqual(scores['a'],0)
        self.assertGreater(scores['b'],0)
        with self.assertRaises(ValueError):
            compare(self.x,dict(short=self.x[:-1]))

    def test_driver(self):
        from .pipeline import full_midi
        import tempfile
        from pathlib import Path
        hits = [dict(state='strike',ms=200,confident=True,shell=False,lift=8,family='crash')]
        def render(rows):
            return self.x if rows[0][1]==49 else self.x*.2
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            rows = full_midi(out,self.x,self.x,self.x,self.rows,hits,self.bank,render)
            self.assertEqual(rows,[(200,49,92)])
            self.assertTrue((out/'Full-MIDI.wav').exists())

    def test_partner(self):
        from .cymbal_midi import hidden_voice
        a = np.ones((8,8))
        b = a.copy()
        b[:,:4] *= .001
        a[:,4:] *= .001
        args = ((49,92),np.stack([a,b]),[(49,92),(42,80)],{49:'crash',42:'closed hat'})
        self.assertIsNone(hidden_voice(a,*args))
        self.assertEqual(hidden_voice(a+b,*args),(42,80))
