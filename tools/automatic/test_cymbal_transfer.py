import tempfile
import unittest
from pathlib import Path
import numpy as np
from .cymbal_transfer import identify, learn, match, _apply
from .pipeline import source_match


class Transfer(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(26).normal(0,.01,(30001,2)).astype('f')
        self.empty = self.x*0
        self.bank = {(52,90):('China',None,self.x),(49,90):('crash',None,self.x)}
        self.examples = learn([(52,90,self.x),(52,90,self.x*1.1)])
        self.rows = [(0,36,100),(0,49,90)]

    def select(self,rows,examples,protected=()):
        return identify(self.x,self.empty,rows,self.bank,protected,examples)[0]

    def test_select(self):
        self.assertEqual(self.select(self.rows,self.examples),[(0,36,100),(0,52,90)])
        self.assertEqual(self.select(self.rows,self.examples[:1]),self.rows)
        self.assertEqual(self.select(self.rows,self.examples,[0]),self.rows)

    def test_layers(self):
        rows = self.rows+[(0,52,85)]
        self.assertEqual(self.select(rows,self.examples),rows)

    def test_no_source_copy(self):
        y,_ = match(self.x,self.empty,self.empty,self.rows)
        np.testing.assert_array_equal(y,self.empty)

    def test_gain(self):
        y,_ = match(self.x,self.empty,self.x*.4,self.rows)
        self.assertLess(np.std(y-self.x),.6*np.std(self.x))
        np.testing.assert_allclose(_apply(self.x,np.zeros((31,13,2))),self.x,atol=1e-7)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            match(self.x,self.empty[1:],self.x,self.rows)
        with self.assertRaises(ValueError):
            self.select(self.rows*2,self.examples)

    def test_pipeline(self):
        calls = []
        def bounce(rows):
            calls.append(rows)
            return self.empty if len(calls)==1 else self.x
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'test'
            rows = source_match(out,self.x,self.rows,self.bank,bounce,self.examples)
            self.assertEqual(calls,[[(0,36,100)],[(0,52,90)]])
            self.assertEqual(rows,sum(calls,[]))
            self.assertTrue((out/'Matched.wav').exists())
