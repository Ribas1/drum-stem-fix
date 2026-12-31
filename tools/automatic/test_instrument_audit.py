import unittest
import numpy as np
from .instrument_audit import calibrated,fit,scan,inspect,group


class Audit(unittest.TestCase):
    def setUp(self):
        time = np.arange(7680)/48000
        def sound(freq):
            x = np.sin(2*np.pi*freq*time)*np.exp(-time*10)
            return ('kit',None,np.column_stack([x,x]))
        self.bank = {(47,90):sound(110),(50,90):sound(5400),(42,90):sound(8500)}
        self.labels = {42:'closed hat'}
        self.zero = np.zeros((7680,2))

    def test_quality(self):
        (ids,_),q = calibrated(self.bank,self.labels)
        self.assertIn('tom-47',ids)
        self.assertNotIn('tom-50',ids)
        self.assertLess(q[50],.2)

    def test_overlap(self):
        model,_ = calibrated(self.bank,self.labels)
        clip = np.vstack([self.zero,self.bank[47,90][2]+self.bank[42,90][2]])
        values,_ = inspect(model,clip)
        self.assertGreater(values['tom-47'],.1)
        self.assertGreater(values['closed hat'],.1)

    def test_empty(self):
        model,_ = calibrated(self.bank,self.labels)
        self.assertEqual(inspect(model,np.vstack([self.zero]*2)),({},0.))

    def test_scan(self):
        model,_ = calibrated(self.bank,self.labels)
        source = np.vstack([self.zero]*3+[self.bank[47,90][2]]+[self.zero]*3)
        rows = scan(source,[(480,47,90),(480,42,90)],self.labels,model)
        self.assertEqual(len([r for r in rows if not r['extra']]),1)
        self.assertEqual(next(r['mapped'] for r in rows if r['ms']==480),['closed hat','tom-47'])
        self.assertTrue(any(r['extra'] for r in scan(source,[],self.labels,model)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit({},self.labels)
        with self.assertRaises(ValueError):
            inspect(None,self.zero)

    def test_pool(self):
        from .instrument_audit import ensemble,pooled
        bank=dict(self.bank)
        bank[47,60]=bank[47,90]
        models=ensemble(bank,self.labels)
        x=np.vstack([self.zero,self.bank[47,90][2]])
        weights,error=pooled(models,x)
        self.assertAlmostEqual(weights['tom-47'],1.)
        self.assertLess(error,.001)
        self.assertNotIn('tom-50',weights)
        with self.assertRaises(ValueError):
            pooled([],x)
