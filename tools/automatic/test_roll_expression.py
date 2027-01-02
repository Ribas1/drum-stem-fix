import tempfile
import json
from pathlib import Path
from unittest.mock import patch
from scipy.io import wavfile
from . import pipeline
import unittest

import numpy as np
from .roll_expression import passages, match
from .roll_recovery import recover
from .pipeline import render_rolls
from .test_roll_recovery import fixture


class Expression(unittest.TestCase):
    def test_follow_pitch_and_accents(self):
        for pitch,expected in [(115,43),(230,47)]:
            levels=[]
            for gain in (.5,1.1):
                x=np.zeros((48000,2),dtype='f')
                u=np.arange(1440)/48000
                for ms,f,g in [(180,115,1),(255,pitch,gain),(330,230,1)]:
                    z=sum(np.sin(2*np.pi*b*u) for b in (f,1600,7500))
                    x[ms*48:ms*48+len(u)]=(z*g*.2*np.exp(-u/.014))[:,None]
                _,log=recover(x,[[180,43,90],[330,47,90]])
                self.assertEqual(len(log),1)
                self.assertEqual(log[0]['note'],expected)
                levels.append(log[0]['velocity'])
            self.assertLess(*levels)

    def test_already_mapped_and_locked(self):
        x,rows=fixture([200,260,320])
        rows.insert(1,[260,47,90])
        self.assertEqual(passages(x,rows,[]),[[200,260,320]])
        self.assertEqual(passages(x,rows,[],[(305,313)]),[])
        self.assertEqual(recover(x,rows)[1],[])

    def test_source_controls_attack_and_body(self):
        x,rows=fixture([200,260,320])
        events,hits=recover(x,rows)
        kit=x.copy()
        kit[260*48:272*48]*=.3
        kit[274*48:290*48]*=1.5
        with tempfile.TemporaryDirectory() as d:
            y,log=render_rolls(d,x,events,hits,x*0,kit)
        self.assertLess(log[0]['after_db'],log[0]['before_db'])
        self.assertGreater(abs(y[260*48:270*48]).max(),abs(kit[260*48:270*48]).max())
        self.assertTrue(np.array_equal(kit[:190*48],y[:190*48]))
        self.assertTrue(np.array_equal(kit[420*48:],y[420*48:]))

    def test_no_gain_on_perfect_or_empty_bus(self):
        x,rows=fixture([200,260,320])
        for fixed,roll in [(x,x*0),(x*0,x)]:
            y,log=match(x,fixed,roll,[[200,260,320]])
            self.assertTrue(np.array_equal(y,roll))
            self.assertEqual(log[0]['strength'],0)
        with self.assertRaises(ValueError):
            match(x,x[:-1],x,[])

    def test_driver_bounces_partition_and_exports_audio(self):
        x,rows=fixture([200,260,320])
        def transcribe(_,draft):
            draft.mkdir()
            wavfile.write(draft/'Original-Drums.wav',48000,x)
        def bounce(dest,events):
            times=json.loads((dest/'roll-groups.json').read_text())
            self.assertEqual(times,[[200,260,320]])
            self.assertEqual([r[0] for r in events],times[0])
            return {'roll_buses':(x*0,x*.6)}
        with tempfile.TemporaryDirectory() as root:
            dest=Path(root)/'out'
            with patch.multiple(pipeline,measure=lambda *_:({},{}),
                    refine=lambda *_:(rows,[]),features=lambda *_:{},
                    audit=lambda *_:[],shortlist=lambda *_:[]):
                pipeline.run('input',dest,transcribe,lambda _:None,bounce,
                             lambda _,r,*args:r,crash_notes=None)
            rate,y=wavfile.read(dest/'Roll-Drums.wav')
            self.assertEqual(rate,48000)
            self.assertLess(np.linalg.norm(x-y),np.linalg.norm(x*.4))
            self.assertTrue((dest/'roll-expression.json').exists())
