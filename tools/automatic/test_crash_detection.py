import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .crash_detection import apply
from .recover_performance import recover
from . import pipeline


def recording(times):
    rng = np.random.default_rng(42)
    audio = np.zeros((48000*4,2),dtype='f')
    for t in times:
        seconds = np.arange(24000)/48000
        noise = rng.normal(size=(len(seconds),2))
        high = sosfilt(butter(5,10000,fs=48000,output='sos'),noise,axis=0)
        env = (1-np.exp(-seconds*35))*np.exp(-seconds*3)
        audio[t*48:t*48+len(env)] += .12*high*env[:,None]
    return audio


class CrashTests(unittest.TestCase):
    def test_irregular_attacks_without_midi_or_prior_crash(self):
        times = [370,629,1276,2110,2537]
        audio = recording(times)
        rows,_ = apply(audio,audio,[])
        np.testing.assert_allclose([r[0] for r in rows],times,atol=35)
        self.assertEqual(rows,apply(audio*.5,audio*.5,[])[0])

    def test_no_interpolation_or_retrigger_on_decay(self):
        audio = recording([500,1500,2500])
        rows,_ = apply(audio,None,[])
        np.testing.assert_allclose([r[0] for r in rows],[500,1500,2500],atol=35)
        self.assertFalse(apply(audio,audio*0,[])[0])

    def test_concurrent_and_preserved(self):
        audio = recording([500,1100,2100])
        old = [(500,38,100),(500,42,80),(1100,110,93),(2100,36,110)]
        rows,hits = apply(audio,audio,old,[2100])
        self.assertTrue(set(old)<=set(rows))
        self.assertEqual(len(rows),5)
        self.assertEqual([r['decision'] for r in hits],['add','existing','protected'])
        self.assertEqual(rows,apply(audio,audio,rows,[2100])[0])

    def test_reject_short_transients_and_misalignment(self):
        audio = recording([])
        audio[24000:24300] = np.random.default_rng(5).normal(size=(300,2))
        self.assertFalse(apply(audio,audio,[])[0])
        with self.assertRaises(ValueError):
            apply(audio,audio[:-1],[])

    def test_host_exports_and_recovery(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            def transcribe(source,dest):
                dest.mkdir()
                for kind in ('Original','Preclean'):
                    wavfile.write(dest/(kind+'-Drums.wav'),48000,recording([723]))
            bounced = []
            with patch.object(pipeline,'measure',return_value=(None,{})), \
                 patch.object(pipeline,'refine',return_value=([(100,36,90)],[])):
                rows = pipeline.run(folder,folder/'run',transcribe,lambda d:None,
                                    lambda d,e:bounced.extend(e),lambda d,e,*a:e)
            self.assertEqual(rows,bounced)
            self.assertEqual([n for _,n,_ in rows],[36,49])
            self.assertEqual(json.loads((folder/'run/crash-detection.json').read_text())[0]['decision'],'add')
            result = recover(folder/'run/draft/Original-Drums.wav',[],folder/'take')
            self.assertEqual([n for _,n,_ in result],[49])
