import unittest
import numpy as np
from . import performance_match as m


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(42).normal(0,.01,(48000,2))
        self.env=m.envelopes(self.x)

    def test_strike_has_relative_time(self):
        x=np.full((4,500),-90.)
        x[0,106:140]=-15
        self.assertEqual(m.strike(x,200,0),(12,-15.,75.))
        self.assertIsNone(m.strike(x,200,1)[0])

    def test_lock_edges(self):
        for t in (220,500,680):
            self.assertFalse(m.allowed(t,1000,[(500,600)]))
        self.assertTrue(m.allowed(219,1000,[(500,600)]))

    def test_spacing(self):
        self.assertTrue(m.cymbal_context(None,[50,250,450,650]))
        self.assertFalse(m.cymbal_context(None,[50,250,340]))

    def test_no_change_on_identity(self):
        rows=[[150,36,100],[360,38,100],[700,49,80]]
        result,changes,_=m.refine(self.x,self.x,rows,{49:'crash'},{},[],[],self.env,self.env)
        np.testing.assert_array_equal(result,self.x)
        self.assertFalse(changes)

    def test_invalid_alignment(self):
        with self.assertRaises(ValueError):
            m.refine(self.x,self.x[:-1],[],{},{},[],[],self.env,self.env)

    def test_prior_tom_and_lock(self):
        rows=[[150,47,105],[150,36,100],[700,49,80]]
        y,changes,_=m.refine(self.x,self.x*.6,rows,{49:'crash'},{},[(680,720)],[150],
                              self.env,self.env)
        np.testing.assert_array_equal(y,self.x*.6)
        self.assertFalse(changes)

    def test_previous_hit_does_not_block_tom(self):
        # The previous note has a positive absolute time but negative offset.
        x=self.x.copy()
        ref=x.copy()
        ref[25000:29000]+=np.sin(np.arange(4000)[:,None]*2*np.pi*113/48000)*.01
        kit={47:np.ones((3,len(m.pm.LOW)-1))}
        rows=[[390,36,90],[500,47,95]]
        _,changes,_=m.refine(ref,x,rows,{},kit,[],[],m.envelopes(ref),self.env)
        self.assertTrue(any(kind=='tom' for _,kind,_,_ in changes))

    def test_mismatched_cymbals_cannot_add_layer(self):
        y,added=m.layer_pass(self.x,self.x,[[200,49,90],[400,36,100],[600,42,90]],
                             {49:'crash',42:'hat'},{49:self.x},[],self.env,self.env)
        self.assertFalse(added)
        np.testing.assert_array_equal(y,self.x)

    def test_deduplicate_weak_extra(self):
        a=np.full((4,500),-65.)
        b=a.copy()
        b[0,100:130]=-30
        ev=[dict(ms=t,scores={'kick':.01},mapped=['kick']) for t in (200,202)]
        self.assertEqual(m.audit([],{},ev,a,b),[(200,'kick','possible extra',False)])

    def test_correct_delayed_low_body(self):
        time=np.arange(len(self.x))/48000
        click=.04*np.cos(2*np.pi*2100*time)*np.exp(-((time-.400)/.004)**2)
        def kick(at):
            y=click+.18*np.sin(2*np.pi*62*(time-at))*np.exp(-((time-at-.018)/.018)**2)
            return np.stack((y,y),axis=1)
        ref,old=kick(.416),kick(.400)
        a,b=map(m.envelopes,[ref,old])
        s=slice(320*48,680*48)
        new=m.shell_edit(ref[s],old[s],'kick',400,a,b,175)
        c=m.envelopes(new)
        def gap(env,t):
            return abs(m.strike(env,t,0)[0]-m.strike(a,400,0)[0])
        self.assertLess(gap(c,80),gap(b,400))
        self.assertEqual(m.strike(c,80,2)[0],m.strike(b,400,2)[0])

    def test_locked_simultaneous_hit(self):
        y,added=m.layer_pass(self.x,self.x,[[200,42,90],[400,36,100],[600,42,90]],
                             {42:'hat'},{42:self.x},[(400,401)],self.env,self.env)
        np.testing.assert_array_equal(y,self.x)
        self.assertFalse(added)
