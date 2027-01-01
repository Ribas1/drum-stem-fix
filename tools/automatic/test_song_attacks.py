import unittest
import numpy as np
from . import song_attacks as sa


class SongTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0,.01,(48000,2))
        self.labels = {42:'closed hat',49:'crash'}

    def test_features(self):
        a,b = sa.features(self.x[:15360])
        self.assertEqual((len(a),len(b)),(31,80))
        np.testing.assert_allclose(a,sa.features(self.x[:15360]*.5)[0])
        with self.assertRaises(ValueError):
            sa.features(self.x)

    def test_no_training_leakage(self):
        rows = [(t,) for t in range(0,121000,250)]
        seen = []
        for train,test in sa.folds(rows):
            seen.extend(test)
            for i in test:
                self.assertTrue(all(abs(rows[i][0]-rows[j][0])>=1000 for j in train))
        self.assertEqual(sorted(seen),list(range(len(rows))))

    def test_hidden_label(self):
        rng = np.random.default_rng(9)
        data = [(t*1000,t%3==0,75*(t%2),rng.random(31),rng.random(80))
                for t in range(60)]
        a = sa.scores(data)
        data[4] = (4000,True,100,*data[4][3:])
        b = sa.scores(data)
        for key in ['tom','cymbal','unusual kick']:
            self.assertEqual(a[4000,key],b[4000,key])

    def test_boundaries_and_locks(self):
        rows = [(10,36,90),(400,36,90),(401,47,80),(700,49,100)]
        self.assertTrue(sa.examples(self.x,rows,self.labels)[0][1])
        self.assertFalse(sa.examples(self.x,rows,self.labels,[(530,610)]))
        self.assertFalse(sa.isolated(self.x,rows,self.labels,[(530,610)]))
        with self.assertRaises(ValueError):
            sa.examples(self.x,rows,self.labels,[(30,10)])

    def test_sparse(self):
        original = self.x.copy()
        rows = [(400,36,100)]
        self.assertEqual(sa.review(self.x,rows,self.labels),[])
        np.testing.assert_array_equal(original,self.x)
        self.assertIsNone(sa.fit(np.ones((6,2)),[0]*6))

    def test_isolation(self):
        rows = [(300,42,90),(355,36,90),(650,49,100)]
        data = sa.isolated(self.x,rows,self.labels)
        self.assertEqual([r[0] for r in data],[650])

    def test_repeat(self):
        tail = np.exp(-np.arange(38)/9)
        self.assertIsNone(sa.repeat_score([tail],tail))
        self.assertLess(sa.repeat_score([tail]*10,tail)[1],3.5)
        trial = tail.copy()
        trial[16:] += tail[:-16]*.6
        offset,score = sa.repeat_score([tail]*10,trial)
        self.assertGreater(score,3.5)
        self.assertLessEqual(abs(offset-64),12)

    def test_centered_requires_donors(self):
        self.assertEqual(sa.centered(self.x,[(300,36,90)],self.labels),{})

    def test_isolated_invalid_lock(self):
        with self.assertRaises(ValueError):
            sa.isolated(self.x,[],self.labels,[(20,10)])

    def test_no_side_signal_required(self):
        # A centered change must remain visible to the pitch descriptor.
        t = np.arange(7680)/48000
        clip = np.zeros((15360,2))
        clip[7680:] = np.sin(2*np.pi*60*t)[:,None]
        before = sa.features(clip)[0]
        clip[7680:] += .25*np.sin(2*np.pi*140*t)[:,None]
        self.assertGreater(np.linalg.norm(sa.features(clip)[0]-before),1.)
