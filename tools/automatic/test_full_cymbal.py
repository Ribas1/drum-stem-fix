import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import full_cymbal as fc,replacement_pipeline as rp


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.labels={49:'crash',52:'China'}
        self.old=[(200,49,85),(500,49,76),(910,49,90)]
        self.rows=[(200,52,85),(500,52,76),(910,49,90)]
        self.rng=np.random.default_rng(42)
        self.x=self.rng.normal(0,.01,(72000,2)).astype('f')
        self.base=self.rng.normal(0,.01,self.x.shape).astype('f')

    def buses(self,a,b,notes):
        self.assertEqual(notes,self.rows[:2])
        return tuple(self.rng.normal(0,.01,((b-a)*48,2)).astype('f') for _ in range(2))

    def test_group(self):
        self.assertEqual(list(fc.groups(self.old,self.rows,self.labels)),[(200,910,self.rows[:2])])

    def test_unchanged(self):
        result,log=fc.render(self.x,self.base,self.rows,self.rows,self.labels,None)
        self.assertTrue(np.array_equal(result,self.base))
        self.assertEqual(log,[])

    def test_region_and_recomposition(self):
        bus=[]
        y,_=fc.render(self.x,self.base,self.old,self.rows,self.labels,self.buses,
                      capture=lambda *args:bus.append(args))
        a,b,d,m,g=bus[0]
        self.assertTrue(np.array_equal(y[:48*a],self.base[:48*a]))
        self.assertTrue(np.array_equal(y[48*b:],self.base[48*b:]))
        self.assertTrue(np.allclose(y[48*a:48*b],(1-g)*self.base[48*a:48*b]+g*(d+m)))
        self.assertTrue(np.all(g[48*20:-48*25]==1))
        self.assertGreater(np.std(m[48*450:48*640]),.0001)

    def test_phase_not_inherited(self):
        shell,metal=self.buses(180,910,self.rows[:2])
        fn=lambda *args:(shell,metal)
        a,_=fc.render(self.x,self.base,self.old,self.rows,self.labels,fn)
        b,_=fc.render(self.x,-self.base,self.old,self.rows,self.labels,fn)
        self.assertTrue(np.array_equal(a[9600:42000],b[9600:42000]))

    def test_velocity_rejected(self):
        with self.assertRaises(ValueError):
            list(fc.groups(self.old,[(200,52,86)]+self.rows[1:],self.labels))

    def test_time_rejected(self):
        with self.assertRaises(ValueError):
            list(fc.groups(self.old,[(205,52,85)]+self.rows[1:],self.labels))

    def test_drum_edit_rejected(self):
        with self.assertRaises(ValueError):
            list(fc.groups(self.old+[(200,36,90)],self.rows+[(200,38,90)],self.labels))

    def test_pad_rejected(self):
        with self.assertRaises(ValueError):
            list(fc.groups(self.old,self.rows,self.labels,[400]))

    def test_unrelated_layer_rejected(self):
        layer=[(340,42,90)]
        with self.assertRaises(ValueError):
            list(fc.groups(self.old+layer,self.rows+layer,self.labels))

    def test_misalignment(self):
        with self.assertRaises(ValueError):
            fc.render(self.x,self.base,self.old,self.rows,self.labels,lambda *a:(self.x,self.x))

    def test_attack_guard(self):
        rows=[(220,36,78),(300,45,95),(425,38,88)]
        self.assertEqual(len(fc.check_drums(self.x,self.x.copy(),rows,200,600)),3)
        with self.assertRaises(ValueError):
            fc.check_drums(self.x,self.base,rows,200,600)
        with self.assertRaises(ValueError):
            fc.check_drums(self.x,.5*self.x,rows,200,600)

    def test_unapproved_take(self):
        with TemporaryDirectory() as d:
            report=rp.run(Path(d)/'q',self.x,self.base,self.rows,self.rows,[],self.labels,None)
            self.assertEqual(report['status'],'incomplete')
            self.assertFalse(report['ready_for_listening'])
