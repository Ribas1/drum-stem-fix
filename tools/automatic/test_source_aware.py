import unittest
import numpy as np
from .source_aware import plan, preserve, outliers, shape_hats, snare_voice, power


class SourceAwareTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000, 2), dtype="f")
        self.rng = np.random.default_rng(42)
        self.notes = [(t,24,80) for t in (100,280,460,640,820)]
        for t,_,_ in self.notes:
            s = slice(t*48,(t+32)*48)
            self.x[s] = self.rng.normal(0,.01,self.x[s].shape)

    def test_short_run_with_overlap(self):
        rows = self.notes + [(280,38,100),(460,49,100)]
        result,report = plan(self.x, rows)
        self.assertIn((280,24,80),result)
        self.assertIn((460,24,80),result)
        self.assertIn((460,49,100),result)
        self.assertTrue(any(t==100 and n==42 and v<80 for t,n,v in result))
        self.assertTrue(report["envelope"])

    def test_sustained_and_sparse_unchanged(self):
        wash = self.rng.normal(0,.05,self.x.shape).astype("f")
        self.assertEqual(plan(wash,self.notes)[0],self.notes)
        self.assertEqual(plan(self.x,self.notes[::2])[0],self.notes[::2])

    def test_return_requires_weak_report_and_no_attack(self):
        notes = [(20,38,100),(100,25,90)]
        reports = [{"ms":100, "raw":{"confident":False},
                    "clean":{"confident":False}, "decay_db":-6}]
        self.assertEqual(plan(self.x,notes,reports)[0],notes)
        self.assertEqual(plan(self.x*0,notes)[0],notes)
        self.assertEqual(plan(self.x*0,notes,reports)[0],notes[:1])
        reports[0]["clean"]["confident"] = True
        self.assertEqual(plan(self.x*0,notes,reports)[0],notes)

    def test_choke_stays_on_lane(self):
        hats = self.rng.normal(0,.1,self.x.shape).astype("f")
        shaped = shape_hats(hats,{"envelope":[(100,185,-20,0)]})
        self.assertLess(power(shaped,100,95,145),power(hats,100,95,145)-12)
        np.testing.assert_array_equal(shaped[285*48:],hats[285*48:])
        np.testing.assert_array_equal(shaped[:125*48],hats[:125*48])

    def test_repeated_outliers_only(self):
        f = {i:(-20,-30,600) for i in range(8)}
        f.update({20:(-32,-80,600),21:(-33,-79,600),22:(-32,-81,20)})
        self.assertFalse(outliers(f))
        f[22] = (-32,-81,600)
        self.assertEqual(outliers(f),{20,21,22})
        self.assertFalse(outliers({i:(-32,-81,600) for i in range(8)}))

    def test_source_punch_in(self):
        kit = np.full_like(self.x,.2)
        out = preserve(kit,self.x,{"pads":[100]},[(760,36,100)])
        np.testing.assert_allclose(out[4800:5900],self.x[4800:5900],atol=2e-8)
        np.testing.assert_array_equal(out[690*48:],kit[690*48:])
        with self.assertRaises(ValueError):
            preserve(kit,self.x,{"pads":[100]},[(220,36,100)])

    def test_bounded_snare_selection_and_dynamics(self):
        times = np.arange(len(self.x))/48000
        dark = np.column_stack([np.sin(2*np.pi*210*times)]*2).astype("f")
        bright = np.column_stack([np.sin(2*np.pi*3000*times)]*2).astype("f")
        snares = [(t,38,105) for t,_,_ in self.notes]
        _,delta = snare_voice(dark,bright,snares)
        self.assertEqual(delta,5)
        self.assertEqual(snare_voice(dark,bright,snares[:3])[1],0)
        dark[:200*48] *= .25
        dark[800*48:] *= 2.
        changed,_ = plan(dark,snares)
        self.assertLess(changed[0][2],105)
        self.assertGreater(changed[-1][2],105)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            plan(self.x,[(1000,38,100)])
        with self.assertRaises(ValueError):
            snare_voice(self.x,self.x[:-1],self.notes)

    def test_mix_null(self):
        from .source_aware import check_pair
        zero = self.x*0
        self.assertAlmostEqual(check_pair(zero,self.x,zero,self.x*.6,.6),0.)
        with self.assertRaises(ValueError):
            check_pair(zero,self.x,zero,self.x*.6+.01,.6)
        with self.assertRaises(ValueError):
            check_pair(zero,self.x,zero,self.x[:-1],.6)
