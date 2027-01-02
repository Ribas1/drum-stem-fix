import unittest
import numpy as np
from . import cymbal_reconcile as cr


class ReconcileTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((144000,2),dtype='f')
        self.e=np.full((2,3000),-65.)
        self.bank={42:{110:np.ones((33600,2),dtype='f')}}
        self.labels={42:'closed hat',49:'crash'}
        self.rows=[(200,42,90),(400,42,100),(600,42,95),(1000,42,100)]

    def plan(self,rows,draft=(),pads=()):
        return cr.plan(self.x,rows,draft,self.bank,self.labels,pads,analysis=self.e)

    def test_no_grid_insertion(self):
        self.assertEqual(self.plan(self.rows),(self.rows,[]))

    def test_source_onset_and_pad(self):
        self.e[:,800:900]=-34
        rows,log=self.plan(self.rows)
        self.assertEqual(len(log),1)
        self.assertEqual(self.plan(rows),(rows,[]))
        self.assertEqual(self.plan(self.rows,pads=[780]),(self.rows,[]))

    def test_masked_needs_both(self):
        draft=[(780,42,101)]
        r=[(700,38,103)]
        self.e[1,780:900]=-33
        self.assertEqual(self.plan(r,draft),(r,[]))
        self.e[0,748:860]=-32
        notes,log=self.plan(r,draft)
        self.assertIn(r[0],notes)
        self.assertEqual(log[0]['kind'],'masked')
        self.assertEqual(self.plan(notes,draft),(notes,[]))

    def test_independent_attacks(self):
        self.e[0,400:405]=-32
        self.e[0,430:438]=-34
        self.assertTrue(cr._independent(self.e[0],400,430))
        self.e[0,400:440]=-32
        self.assertFalse(cr._independent(self.e[0],400,430))

    def test_choked_sample(self):
        take=np.random.default_rng(42).normal(0,.01,(33600,2)).astype('f')
        self.assertIn(49,cr._sustained({49:{100:take}},self.labels))
        take[12000:]=0
        self.assertEqual(cr._sustained({49:{100:take}},self.labels),{})

    def test_partial_stack(self):
        take=np.random.default_rng(8).normal(0,.01,(33600,2)).astype('f')
        self.bank[49]={120:take}
        self.e[:]=-35
        hats=[(t,42,95) for t in (210,750,1290,1830)]
        layers=[(750,49,100),(1830,49,100)]
        r=sorted(hats+layers)
        result,_=self.plan(r,hats)
        self.assertEqual(result,[(t,49,95) for t,n,v in hats])
        self.assertEqual(self.plan(r,r),(r,[]))
        self.assertEqual(self.plan(hats,hats),(hats,[]))

    def test_no_source_copy(self):
        x=np.random.default_rng(12).normal(0,.02,self.x.shape).astype('f')
        y,rows,log=cr.render(x,self.x,[],[],{},self.labels)
        self.assertFalse(np.any(y))
        self.assertEqual((rows,log),([],[]))

    def test_phrase_boundary(self):
        take=np.random.default_rng(8).normal(0,.01,(33600,2)).astype('f')
        self.bank[49]={120:take}
        self.labels[25]='partial hat'
        self.e[:]=-35
        r=[(t,42,95) for t in (210,750,1290,1830)]
        r=sorted(r+[(750,49,100),(1830,49,100),(2370,25,100),(2370,49,100)])
        self.assertEqual(self.plan(r),(r,[]))

    def test_silence(self):
        base=np.random.default_rng(16).normal(0,.002,self.x.shape).astype('f')
        y,_,_=cr.render(self.x,base,[],[],{},self.labels)
        self.assertFalse(np.any(y[960:-960]))

    def test_integration(self):
        from . import reconcile_pipeline as rp
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'diagnostic'
            r=rp.run(folder,self.x,self.x,[],[],{},self.labels,
                     approved=(self.x,[],'Synthetic reference'),native=True)
            self.assertTrue(r['passed'])
            self.assertTrue((folder/'Trial.sfr').exists())
            self.assertTrue((folder/'musical-review.json').exists())

    def test_confirmed_double_is_boundary(self):
        take=np.random.default_rng(8).normal(0,.01,(33600,2)).astype('f')
        self.bank[49]={120:take}
        self.labels[25]='partial hat'
        self.e[:]=-35
        hats=[(t,42,95) for t in (210,750,1290,1830)]
        edge=[(2370,25,100),(2370,49,100)]
        r=sorted(hats+[(750,49,100),(1830,49,100)]+edge)
        notes,_=self.plan(r,hats+edge)
        self.assertEqual(notes,[(t,49,95)for t,n,v in hats]+edge)
