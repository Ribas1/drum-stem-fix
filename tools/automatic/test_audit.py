import unittest
import numpy as np
from .audit import candidates


class Audit(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((48000,2),dtype='f')
        self.x[24000:24960] = np.random.default_rng(7).normal(0,.15,(960,2))

    def test_onset_and_preserved_exclusion(self):
        self.assertTrue(candidates(self.x,[])['unmatched'])
        self.assertFalse(candidates(self.x,[(500,36,90)])['unmatched'])
        self.assertFalse(candidates(self.x,[],preserved=[500])['unmatched'])
        self.assertFalse(candidates(self.x*0,[])['unmatched'])

    def test_same_lane_only_and_input_unchanged(self):
        events = [(570,38,95),(500,36,80),(500,38,90)]
        self.assertEqual(candidates(self.x,events)['close'],[(570,38,70)])
        self.assertEqual(events[0][0],570)

    def test_conflict_requires_agreement_and_no_overlap(self):
        model = dict(note=51,confident=True)
        voice = dict(ms=500,selected=42,raw=model,clean=model)
        rows = [voice,dict(voice,overlap=True),dict(voice,clean=None)]
        self.assertEqual(candidates(self.x,[],rows)['conflicting'],[(500,42,51)])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            candidates(self.x,[(1000,42,80)])

    def test_isolated_prompt_requires_two_bands_and_both_views(self):
        from .audit import isolated_prompts
        one = dict(unmatched=[(1200,'body',-20,20)])
        both = dict(unmatched=one['unmatched']+[(1205,'high',-32,15)])
        self.assertEqual(isolated_prompts(both,both,[]),[1200])
        self.assertFalse(isolated_prompts(one,both,[]))
        self.assertFalse(isolated_prompts(both,one,[]))
        self.assertFalse(isolated_prompts(both,both,[(1400,36,110)]))
        self.assertFalse(isolated_prompts(both,both,[],[1100]))
