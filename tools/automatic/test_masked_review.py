import unittest
import numpy as np
from . import masked_review as m


class ReviewTests(unittest.TestCase):
    def setUp(self):
        time = np.arange(7680)/48000
        tone = np.sin(2*np.pi*145*time)*np.exp(-15*time)
        self.tom = np.column_stack((tone, .25*tone))
        self.clip = np.zeros((15360, 2))
        self.labels = {42:'closed hat', 24:'partial hat', 49:'crash'}
        self.model = m.prepare({(47, 90):(None, None, self.tom)}, self.labels)

    def test_tom_under_centered_kick(self):
        self.clip[7680:] = self.tom + np.sin(np.arange(7680)[:,None]*.008)
        hits = m.review(self.clip, [(160,36,90)], self.labels, self.model, {}, [])
        self.assertEqual(hits[0][0][:2], (160,'tom-47'))
        self.assertEqual(hits[0], hits[2])

    def test_ignore_near_mono(self):
        self.clip[7680:] = self.tom[:,0:1] + .001*self.tom
        self.assertEqual(m.pitched(self.model, self.clip), [])

    def test_existing_tom(self):
        self.clip[7680:] = self.tom
        rows = [(160,36,90),(160,47,80)]
        self.assertFalse(m.review(self.clip, rows, self.labels, self.model, {}, [])[0])

    def test_keep_layers_separate(self):
        rows = [(160,24,80)]
        prior = [(161,'closed hat',.6),(160,'crash',.8)]
        strikes, changes, extra = m.review(self.clip, rows, self.labels, self.model, {}, prior)
        self.assertEqual(changes, prior[:1])
        self.assertEqual(strikes, prior[1:])
        self.assertFalse(extra)
        self.assertEqual(rows, [(160,24,80)])

    def test_lock(self):
        self.clip[7680:] = self.tom
        hits = m.review(self.clip, [(160,36,90)], self.labels, self.model, {},
                        [(161,'crash',.7)], [(174,200)])
        self.assertEqual(hits, ([],[],[]))

    def test_repeat_and_decay(self):
        rng = np.random.default_rng(42)
        cymbal = rng.normal(size=(7680,2))*np.exp(-np.arange(7680)[:,None]/1400)
        curves = m.tails({(49,90):(None,None,cymbal)})
        self.clip[7680:] = cymbal
        rows = [(160,49,100)]
        def hits():
            return m.review(self.clip, rows, self.labels, self.model, curves, [])[2]
        self.assertFalse(hits())
        self.clip[7680+3072:] += cymbal[:-3072]
        self.assertLessEqual(abs(hits()[0][0]-224),12)
        rows.append((224,38,100))
        self.assertFalse(hits())

    def test_edges(self):
        self.assertFalse(m.review(self.clip, [(0,36,100)], self.labels, self.model, {}, [])[0])
        with self.assertRaises(ValueError):
            m.review(self.clip, [], self.labels, self.model, {}, [], [(5,4)])
