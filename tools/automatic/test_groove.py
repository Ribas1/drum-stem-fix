import unittest
import numpy as np
from .groove import pulse,recover,render


def recording(step=186,offset=0):
    ticks=np.delete(np.arange(19),[4,14])
    rows=[[int(150+offset+j*step),36,100] for j in ticks]
    x=np.zeros(((rows[-1][0]+250)*48,2),'f')
    u=np.arange(3600)/48000
    for t,n,v in rows:
        x[t*48:t*48+len(u)]=(np.sin(u*2*np.pi*71)*np.exp(-u/.031))[:,None]*.25
    return x,rows


class Groove(unittest.TestCase):
    def test_jitter_rest_and_offset(self):
        for step,offset in [(164,0),(208,333),(250,700)]:
            x,r=recording(step,offset)
            target=r[8][0]
            r[8][0]-=18
            r[8][2]=81
            out,log=recover(x,r)
            self.assertEqual(len(out),len(r))
            self.assertLess(abs(out[8][0]-target),10)
            self.assertGreater(out[8][2],81)
            self.assertEqual(recover(x,r,dynamics=False)[0][8][2],81)
            self.assertEqual(recover(x,r,[target])[0][8],r[8])
            self.assertEqual(recover(x*0,r),(r,[]))

    def test_no_grid_fill_swing_or_doubles(self):
        x,r=recording()
        self.assertEqual(recover(x,r),(r,[]))
        t=r[7][0]
        r.insert(8,[t+47,36,103])
        r.extend([[t,38,47],[t,49,108]])
        self.assertEqual(recover(x,r)[1],[])
        self.assertIsNone(pulse(np.cumsum([120,235]*10),10))

    def test_corrected_bus_only(self):
        x,r=recording()
        t=r[8][0]
        a=x.copy()
        a[t*48:(t+75)*48]*=.5
        y,report=render(x,a,a,r,[dict(ms=t,note=36,after=r[8])])
        self.assertLess(report[0]['after_db'],report[0]['before_db'])
        self.assertTrue(np.array_equal(y[:(t-12)*48],a[:(t-12)*48]))
        self.assertTrue(np.array_equal(y[(t+175)*48:],a[(t+175)*48:]))
        self.assertTrue(np.array_equal(render(x,a,x,r,[])[0],a))
