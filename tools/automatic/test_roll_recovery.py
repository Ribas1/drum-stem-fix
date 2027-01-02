import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
from scipy.io import wavfile

from . import pipeline
from .roll_recovery import recover


def fixture(times, treble_only=False):
    x = np.zeros((48000,2),dtype='f')
    t = np.arange(1440)/48000
    for ms in times:
        bands = (7500,) if treble_only and ms not in times[::len(times)-1] else (210,1600,7500)
        pulse = sum(np.sin(2*np.pi*f*t) for f in bands)*np.exp(-t/.010)*.2
        x[ms*48:ms*48+len(t)] = pulse[:,None]
    return x, [[times[0],47,90],[times[-1],47,90]]


class RollTests(unittest.TestCase):
    def test_counts_and_shifts(self):
        for start,count,step in [(121,1,86),(321,2,48),(165,3,66),(439,4,58)]:
            times = [start+i*step for i in range(count+2)]
            x,rows = fixture(times)
            result,log = recover(x,rows)
            self.assertEqual([r['ms'] for r in log],times[1:-1])
            self.assertEqual(recover(x,result),(result,[]))
            self.assertEqual(len(rows),2)

    def test_same_map_different_audio(self):
        for times,expected in [([200,440],0),([200,320,440],1),
                               ([200,280,360,440],2),([200,260,320,380,440],3)]:
            x,rows = fixture(times)
            self.assertEqual(len(recover(x,rows)[1]),expected)

    def test_reject(self):
        x,rows = fixture([200,280,360])
        for audio in [x*0,fixture([200,280,360],True)[0],fixture([200,246,360])[0]]:
            self.assertEqual(recover(audio,rows),(rows,[]))
        self.assertEqual(recover(x,rows,[280]),(rows,[]))
        self.assertEqual(recover(x,rows,protected=[(270,290)]),(rows,[]))
        self.assertFalse(recover(x,rows+[[281,42,99]])[1])

    def test_export_receives_detected_events(self):
        x,rows = fixture([200,280,360])
        bounce = Mock(return_value=None)
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/'run'
            def transcribe(_,draft):
                draft.mkdir()
                wavfile.write(draft/'Original-Drums.wav',48000,x)
            with patch.multiple(pipeline,measure=lambda *_:({},{}),
                    refine=lambda *_:(rows,[]),features=lambda *_:{},
                    audit=lambda *_:[],shortlist=lambda *_:[]):
                out = pipeline.run('input',dest,transcribe,lambda _:None,bounce,
                                   lambda _,r,*args:r,crash_notes=None)
            self.assertEqual([r[0] for r in out],[200,280,360])
            bounce.assert_called_once_with(dest,out)
            self.assertEqual(json.loads((dest/'events.json').read_text()),out)
            self.assertEqual(json.loads((dest/'roll-recovery.json').read_text())[0]['ms'],280)
