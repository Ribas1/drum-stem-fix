import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import phrase_voice as pv
from .pipeline import match_phrase_voices


class PhraseVoices(unittest.TestCase):
    def setUp(self):
        self.labels={49:'crash',57:'crash',52:'China',42:'closed hat'}
        u=np.arange(24000)/48000
        def tone(freq,decay):
            return np.column_stack([np.sin(2*np.pi*f*u)*np.exp(-u/decay)*.1
                                    for f in (freq,freq+84)]).astype('f')
        self.bank={49:{100:tone(7100,.08)},57:{100:tone(11200,.27)},
                   52:{100:tone(13500,.14)}}
        self.rows=[[t,49,100] for t in (100,360,635,895,1120)]
        self.source=pv.render_samples(self.bank[57],self.rows,78000)

    def test_spectral_identity_and_overlap(self):
        scores=pv.rank(self.source,self.source*0,self.rows,self.bank,self.labels)
        self.assertEqual(scores[0][1],57)
        self.assertEqual(len(scores),3)
        at=360*48+200
        self.assertTrue(np.allclose(self.source[at],self.bank[57][100][at-4800]+
                                     self.bank[57][100][200]))

    def test_keep_midi_pairs_and_coincident_layers(self):
        rows=self.rows+[[360,57,79],[360,38,95]]
        plans=[dict(rows=rows[:-1],choices={49:[(0.,57),(1.,52)]})]
        self.assertEqual(pv.assign(rows,plans,self.labels,['family']),sorted(rows))
        changed=pv.assign(rows,plans,self.labels,['contrast'])
        self.assertEqual(sorted((t,v) for t,n,v in rows),sorted((t,v) for t,n,v in changed))
        self.assertIn([360,38,95],changed)
        self.assertIn([360,57,79],changed)

    def test_short_final_hit_and_preservation(self):
        self.assertEqual(len(pv.sections(self.rows,[],1180)[0][2]),4)
        self.assertFalse(pv.sections(self.rows,[],1800,[360]))
        self.assertFalse(pv.sections(self.rows[:2],[],1800))

    def test_driver_roundtrip(self):
        def bounce(rows):
            self.assertTrue(all(n in (49,57) for t,n,v in rows))
            return pv.render_samples(self.bank[rows[0][1]],rows,len(self.source))
        with TemporaryDirectory() as tmp:
            out=match_phrase_voices(Path(tmp)/'out',self.source,bounce(self.rows),
                self.source*0,self.rows,[],self.bank,self.labels,bounce)
            self.assertEqual([r[1] for r in out],[57]*len(out))

    def test_perfect_control_unchanged(self):
        r=self.rows
        x=self.source
        h=pv.plan(x,x*0,r,[],self.bank,self.labels)
        y,rows,log=pv.select(x,x,x*0,r,h,self.labels,{'control':x*.1})
        self.assertTrue(np.array_equal(x,y))
        self.assertEqual(rows,r)
        self.assertEqual(log[0]['choice'],'keep')
