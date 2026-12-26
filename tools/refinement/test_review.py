import unittest
import numpy as np
from refinement.review import review, kick_state, articulation, hat
from refinement.plan import proposals, apply


class TestReview(unittest.TestCase):
    def setUp(self):
        self.base = np.full((1200, 8), -65.)
        self.hit = self.base.copy()
        self.hit[500:520] += [35, 32, 30, 25, 16, 10, 4, 3]
        self.rows = [(490,36,100)]
        self.ctx = dict(ms=500, lane='snare', gap_db=6, peer_db=-8,
                        peers=[dict(hit=True)]*3, status='weak compared with repeats')

    def check(self, rows=None, other=None):
        return review(self.hit, self.hit if other is None else other, self.base,
                      self.rows if rows is None else rows, [self.ctx])[0]['suggest']

    def test_overlap(self):
        self.assertTrue(self.check())
        self.assertFalse(self.check(other=self.base))
        self.assertFalse(self.check(self.rows+[(505,38,70)]))
        self.assertFalse(self.check(self.rows+[(520,47,80)]))

    def test_kick_dominates(self):
        self.hit[500:520,1] += 10
        self.assertFalse(self.check())

    def test_pattern_without_agreement(self):
        self.ctx['peers'] = [dict(hit=True), dict(hit=False)]
        self.assertFalse(self.check())

    def test_decay_and_double(self):
        tail = self.hit.copy()
        tail[:,3:6] = -60
        self.assertEqual(kick_state((tail,tail),500),'likely decay')
        self.assertEqual(kick_state((self.hit,self.hit),500),'renewed attack')
        self.assertEqual(kick_state((tail,self.hit),500),'uncertain')

    def test_hat(self):
        self.assertEqual([articulation(x) for x in (-20,-11,-4)],
                         ['closed','partly open','open'])
        a = self.base.copy()
        a[500:860,6:] = np.linspace(-30,-37,360)[:,None]
        b = a.copy()
        b[600:860,6:] = -65
        self.assertTrue(hat((a,a),b,500,[])['extend'])
        for row in [(520,44,70),(695,38,90),(800,49,80)]:
            self.assertIsNone(hat((a,a),b,500,[row]))
        self.assertIsNone(hat((a,b),b,500,[]))

    def test_pool_and_guard(self):
        result = review(self.hit,self.hit,self.base,self.rows,[self.ctx])
        edits = proposals([result,[]],[self.rows,self.rows])
        self.assertEqual(len(edits),1)
        self.assertEqual(proposals([result,[]],[self.rows,[]]),[])
        new = apply(self.rows,edits,{})
        self.assertEqual(len(new),2)
        self.assertEqual(len(self.rows),1)
        with self.assertRaises(ValueError):
            apply(new,edits,{})

    def test_hat_consensus(self):
        item = dict(ms=500,lane='hat',extend=True,state='open',drop_db=-5)
        rows = [(500,42,90)]
        self.assertFalse(proposals([[item],[]],[rows,rows]))
        edits = proposals([[item],[item]],[rows,rows])
        self.assertEqual(apply(rows,edits,{'open':46}),[(500,46,90)])

    def test_alignment(self):
        with self.assertRaises(ValueError):
            review(self.hit,self.base,self.hit[:-1],[],[])

    def test_masked_kick_requires_click_and_bass(self):
        a = self.hit.copy()
        a[450:500,:2] = [-31,-35]
        self.assertEqual(kick_state((a,a),500),'renewed attack')
        a[500:520,3] = -20
        self.assertNotEqual(kick_state((a,a),500),'renewed attack')
