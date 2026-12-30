import unittest
from unittest.mock import patch
import numpy as np
from .crash_detection import split_decay
from .dynamics import match
from .transcription_audit import audit,calibrate,features,articulation,shortlist


class Validation(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000,2),dtype='f')
        t = np.arange(9600)/48000
        self.x[9600:19200] = (.1*np.sin(2*np.pi*80*t)*np.exp(-5*t))[:,None]

    def test_timing_missing_and_extra(self):
        x = features(self.x)
        for t,kind in [(None,'missing'),(255,'timing'),(800,'extra')]:
            e = [] if t is None else [(t,36,90)]
            hints = audit(x,x,e)
            self.assertTrue(any(r['voice']=='kick' and r['kind']==kind for r in hints))
        self.assertFalse(audit(x,x,[],preserved=[200]))
        self.assertFalse(audit(x,x*0,[]))

    def test_sustain_and_attack(self):
        goal = self.x.copy()
        goal[9600:12000]*=.8
        goal[13000:19000]*=1.3
        audio,log = match(goal,self.x,[(200,36,90)],[({36},self.x)])
        self.assertLess(log[0]['attack_db'],0)
        self.assertGreater(log[0]['sustain_db'],0)
        self.assertLess(np.linalg.norm(audio-goal),np.linalg.norm(self.x-goal))
        self.assertFalse(match(goal,self.x,[(200,36,90)],[({36},self.x)],[200])[1])

    def test_unrelated_bus_unchanged(self):
        events = [(200,36,90),(200,47,80)]
        out,log = match(self.x*.5,self.x,events,[({36,47},self.x)])
        np.testing.assert_array_equal(out,self.x)
        self.assertEqual(log,[])
        with self.assertRaises(ValueError):
            match(self.x,self.x,events,[({36},self.x),({36},self.x)])

    def test_split_decay_requires_persistent_body(self):
        p = np.ones((120,3,3))*1e-10
        p[49:73] = np.array([[8,6,4],[8,6,4],[4,3,2]])*1e-5
        p[65:73,:,2] *= .2
        self.assertTrue(split_decay(p,500,-36))
        p[65:73] *= .1
        self.assertFalse(split_decay(p,500,-36))

    def test_labels_and_silence(self):
        bank = []
        for n,hz in [(42,14000),(25,10500),(49,6000),(51,4200)]:
            x = np.zeros_like(self.x)
            x[:9600] = (.1*np.sin(2*np.pi*hz*np.arange(9600)/48000))[:,None]
            bank.append((n,x))
        model = calibrate(bank)
        p = features(np.roll(bank[2][1],9600,axis=0))
        self.assertEqual(articulation(p,200,model)[0],['crash'])
        self.assertEqual(articulation(p*0,200,model)[0],[])
        with self.assertRaises(ValueError):
            calibrate(bank[:1])

    def test_review_exclusions(self):
        peaks = [dict(ms=t,decision='add',split_decay=True) for t in (2000,9000,9200)]
        with patch(__package__+'.transcription_audit.articulation',return_value=(['ride'],.1)):
            items = shortlist(None,None,peaks,True,[(1500,2500)])
            self.assertEqual([x['ms'] for x in items],[9000])
