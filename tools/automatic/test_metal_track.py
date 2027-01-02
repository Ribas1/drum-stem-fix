import unittest
import numpy as np
from .metal_track import apply,proposals,signatures,verify


def fixture(step=390,offset=0,missing=3,mute=False):
    rng=np.random.default_rng(16)
    times=[200+offset+i*step for i in range(9)]
    x=np.zeros(((times[-1]+900)*48,2),'f')
    rows=[]
    u=np.arange(int(step*43))/48000
    y=rng.normal(0,.1,(len(u),2))*np.exp(-u[:,None]/(step*.00065))
    for i,t in enumerate(times):
        if i!=missing or not mute:
            x[t*48:t*48+len(u)]=y
        if i!=missing:
            rows.append([t,49 if i%2==0 else 24,94])
    return x,rows,times,signatures({49:y})


class Tracks(unittest.TestCase):
    def test_follow_source(self):
        for step,offset in [(390,0),(515,373),(735,161)]:
            x,rows,times,bank=fixture(step,offset)
            labels={49:'crash',24:'partial hat'}
            plans=proposals(x,rows,bank,labels)
            self.assertTrue(plans)
            out=apply(rows,plans)
            self.assertEqual(len(out),len(times))
            self.assertLessEqual(abs(out[3][0]-times[3]),18)
            self.assertEqual({n for t,n,v in out},{49})
            self.assertFalse(proposals(x,rows,bank,labels,[times[4]]))

    def test_no_interpolation_in_silence(self):
        x,rows,times,bank=fixture(mute=True)
        for z in [x,x*0]:
            plans=proposals(z,rows,bank,{49:'crash',24:'partial hat'})
            self.assertFalse(any(h['added'] for h in plans))

    def test_protect_perfect_bounce_and_shells(self):
        x,rows,times,bank=fixture()
        rows.append([times[0],36,107])
        plans=proposals(x,rows,bank,{49:'crash',24:'partial hat'})
        self.assertIn(rows[-1],apply(rows,plans))
        y,accepted,report=verify(x,x,x,{'test':(x*.5,[49])},plans)
        self.assertFalse(accepted)
        self.assertTrue(np.array_equal(y,x))
        with self.assertRaises(ValueError):
            verify(x,x[:-1],x,{},plans)
