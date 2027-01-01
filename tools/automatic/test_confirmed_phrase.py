import tempfile
import unittest
from pathlib import Path
import numpy as np
from . import confirmed_phrase as cp


class PhraseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'one.json'
        self.src = np.zeros((144000,2),'f')
        self.labels = {49:'crash',42:'hat'}
        self.beats = [(100+i*400,90-i) for i in range(5)]
        self.shell = [[100,36,90],[900,38,77],[1300,45,91],[1500,36,80]]
        self.metal = [[t,49 if i<3 else 42,v] for i,(t,v) in enumerate(self.beats)]
        self.rows = sorted(self.shell+self.metal+[[2000,42,90]])
        self.c = cp.remember(self.path,self.src,100,2000,49,self.beats)

    def test_pulse_survives_shell_change(self):
        self.assertEqual(cp.switch_warnings(self.rows,self.labels),[(1300,'crash','hat')])
        corrected,loaded,warnings = cp.resolve(self.src,self.rows,self.root,self.labels)
        self.assertEqual(loaded,['one.json'])
        self.assertEqual(warnings,[])
        self.assertEqual(corrected,sorted(self.shell+[[t,49,v] for t,v in self.beats]+[[2000,42,90]]))
        self.assertEqual(cp.apply(self.src,corrected,self.c),corrected)

    def test_different_pulse(self):
        self.metal[-1][0] += 200
        self.assertFalse(cp.switch_warnings(self.metal,self.labels))

    def test_other_recording(self):
        self.src[0,0] = .25
        self.assertEqual(cp.resolve(self.src,self.rows,self.root,self.labels)[:2],(self.rows,[]))
        with self.assertRaises(ValueError):
            cp.apply(self.src,self.rows,self.c)

    def test_protected_or_overlapping(self):
        with self.assertRaises(ValueError):
            cp.apply(self.src,self.rows,self.c,[(1999,2200)])
        (self.root/'two.json').write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):
            cp.resolve(self.src,self.rows,self.root,self.labels)

    def test_invalid_confirmation(self):
        for bad in (dict(voice=36),dict(beats=[]),dict(beats=[[100,0]]),
                    dict(beats=self.beats[::-1]),dict(beats=[[2000,90]])):
            with self.assertRaises(ValueError):
                cp.apply(self.src,self.rows,self.c | bad)

    def test_one_bus_even_with_layered_hats(self):
        def host(events,frames):
            self.assertEqual(events,[(t-100,49,v) for t,v in self.beats])
            self.assertEqual(frames,1900*48)
            return np.full((frames,2),.25)
        _,metal = cp.bounce(self.src,self.rows+[[900,42,60]],self.path,host)
        shell = np.full_like(metal,.125)
        np.testing.assert_array_equal(cp.combine(shell,metal),.375)
        with self.assertRaises(ValueError):
            cp.combine(shell,metal[:-1])
        with self.assertRaises(ValueError):
            cp.combine(shell,metal*4)

    def test_second_crash_voice(self):
        rows = [[t,49 if i<3 else 57,v] for i,(t,v) in enumerate(self.beats)]
        self.assertEqual(cp.switch_warnings(rows,{49:'crash',57:'crash'}),
                         [(1300,'crash (49)','crash (57)')])

    def test_unknown_instrument(self):
        with self.assertRaises(ValueError):
            cp.resolve(self.src,self.rows+[[900,74,60]],self.root,self.labels)
