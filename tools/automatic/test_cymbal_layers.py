import unittest
import numpy as np
from .cymbal_layers import (measure, propose, plan, level_plan, balance_pairs,
                             envelope, calibrate, timeline)


class Layers(unittest.TestCase):
    def setUp(self):
        self.events = [(t,42,90) for t in range(500,6000,500)]
        self.hits = [1000,2500,4000]
        self.events += [(t,38,109) for t in self.hits]
        self.x = np.tile([[-55,0,-59],[-33,0,-41],[-47,0,-51],
                          [-51,0,-55],[-56,0,-60]],(11,1,1)).astype(float)
        self.x[[1,4,7],2] = [-34,-2,-37]

    def detect(self,clean=None,events=None,pads=()):
        return propose(events or self.events,self.x,self.x if clean is None else clean,
                       6200,pads)

    def test_require_coincident_hat_and_snare(self):
        events = list(self.events)
        layers = self.detect()
        self.assertEqual(self.events,events)
        self.assertEqual([(r['ms'],r['note']) for r in layers],
                         [(t,110) for t in self.hits])
        self.assertEqual(self.detect(events=events[:-1]),[])
        self.x[:,2,1] *= -1
        self.assertEqual([r['note'] for r in self.detect()],[49]*3)

    def test_preclean_disagrees_or_existing_layer(self):
        clean = self.x.copy()
        clean[1,2,2] = -52
        self.assertFalse(self.detect(clean))
        self.assertFalse(self.detect(events=self.events+[(1000,49,100)]))
        self.assertFalse(self.detect(pads=[1050]))

    def test_narrow_repeated_tail_abstains(self):
        self.x[[1,4,7],2,2] = -39
        self.assertFalse(self.detect())

    def test_relative_dynamics_follow_source_in_any_position(self):
        for index,pos in enumerate((1,4,7)):
            self.x[pos,2,[0,2]] += 3
            layers = self.detect()
            self.assertEqual(np.argmax([r['accent_db'] for r in layers]),index)
            self.x[pos,2,[0,2]] -= 3
        self.assertEqual([r['accent_db'] for r in self.detect()],[0,0,0])

    def test_common_gain_does_not_change_detection(self):
        expected = self.detect()
        self.x[:,:,[0,2]] -= 12
        self.assertEqual(self.detect(),expected)

    def test_isolated_hat_trims_and_pads(self):
        kit = self.x.copy()
        kit[0,1,0] += 10
        kit[1,1,0] += 10
        edits,_ = level_plan(self.events,self.x,self.x,kit,[])
        self.assertEqual([(r['ms'],r['db']) for r in edits],[(500,-3.5)])
        self.assertFalse(level_plan(self.events,self.x,self.x,kit,[],[500])[0])
        gain = envelope(48000,edits,'hat')
        self.assertLess(gain[24000],1)
        self.assertTrue(np.all(gain[35000:]==1))
        self.assertTrue(np.all(envelope(48000,edits,'crash')==1))

    def test_calibration_equalizes_different_sample_levels(self):
        source = np.random.default_rng(42).normal(0,.01,(16000,2))
        gains = calibrate([source,source*.5],[dict(tail_db=-40,accent_db=0)]*2)
        self.assertAlmostEqual(gains[1]-gains[0],6.0206,places=3)
        with self.assertRaises(ValueError):
            calibrate([np.zeros_like(source)],[{}])

    def test_balance_reduces_overlap_only(self):
        rng = np.random.default_rng(27)
        hats = rng.normal(0,.02,(48000,2))
        new = rng.normal(0,.02,(48000,2))
        e = [(400,42,98)]
        m = measure(hats,timeline(e))
        edits = balance_pairs(hats,hats,new,e,m,m,m,[dict(ms=400)])
        self.assertLess(edits[0]['db'],0)
        self.assertFalse(balance_pairs(hats,hats,new*0,e,m,m,m,[dict(ms=400)]))

    def test_input_guards_and_empty_recording(self):
        x = np.zeros((48000,2),'f')
        self.assertFalse(plan(x,x,[]))
        with self.assertRaises(ValueError):
            plan(x,x[:-1],[])
        with self.assertRaises(ValueError):
            self.detect(self.x[:-1])

    def test_closed_hat_with_late_ring(self):
        rows = self.events + [(t,49,102) for t in (500,2000,3500)]
        self.x[:,2] = [-35,3,-39]
        self.x[:,3] = [-36,3,-40]
        self.x[:,1,2] = -38
        self.assertEqual([r['ms'] for r in self.detect(events=rows)],self.hits)
        self.assertFalse(self.detect(events=rows[:-1]))
        self.assertNotIn(1000,[r['ms'] for r in self.detect(events=rows+[(1180,36,90)])])

    def test_silent_delta_and_unchanged_input(self):
        from .cymbal_layers import render_delta
        x = np.zeros((48000,2),dtype='f')
        notes = [(250,42,110),(250,38,100)]
        result,delta,log = render_delta(x,x,x,x,x,notes,self.fail)
        self.assertEqual(sorted(notes),result)
        self.assertFalse(delta.any())
        self.assertEqual(log,dict(layers=[],trims=[]))
        with self.assertRaises(ValueError):
            render_delta(x,x,x,x,x[:-1],notes,self.fail)
