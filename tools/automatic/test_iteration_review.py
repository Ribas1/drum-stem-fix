import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .iteration_review import review,event_diff
from .adaptive_pipeline import run


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((48000*3,2),dtype='f')
        self.rows=[[t,49,80] for t in (100,675,1250,1825)]

    def test_interleaved_layers(self):
        rows=[[t,15,88] for t,n,v in self.rows]+[[1280,111,90],[1858,111,90],[340,42,50]]
        hits=[h for h in event_diff(self.rows,rows,{}) if h['kind']=='continuity']
        self.assertEqual(hits[0]['after'],[[15],[15],[15,111],[15,111]])

    def test_no_false_change(self):
        self.assertEqual(event_diff(self.rows,self.rows,{}),[])

    def test_missing_before_previous(self):
        draft=self.rows[1:]
        data=review(self.x,self.x,draft,{},dict(previous=(self.x,draft,'same'),
                                                  approved=(self.x,self.rows,'proxy')))
        self.assertEqual(data['status'],'review')
        self.assertEqual(data['comparisons']['approved']['counts'],{'missing':1})

    def test_attack_without_any_annotation(self):
        y=self.x.copy()
        y[48000:52000]=np.random.default_rng(1).normal(0,.1,(4000,2))
        ref=(self.x,[],'no events')
        report=review(y,self.x,[],{},dict(previous=ref,approved=ref))
        self.assertEqual(report['status'],'review')
        self.assertTrue(any(abs(t-1000)<30 for t in report['source_probes_ms']))

    def test_incomplete_cannot_be_accepted(self):
        with TemporaryDirectory() as d:
            result=run(Path(d)/'review',self.x,self.x,self.x,[])
            self.assertTrue(result['passed'])
            self.assertEqual(result['review_status'],'incomplete')
            self.assertFalse(result['ready_for_listening'])

    def test_timing_velocity_and_double(self):
        before=[[200,36,70],[200,49,80],[205,51,80]]
        after=[[220,36,100],[202,51,80]]
        self.assertEqual(sorted(h['kind']for h in event_diff(before,after,{})),
                         ['accent','missing','timing'])
