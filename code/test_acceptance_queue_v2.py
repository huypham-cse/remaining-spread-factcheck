"""Numerical invariants for A5 credit and path construction."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import acceptance_queue_v2 as q


class QueueTests(unittest.TestCase):
    def test_credit_exact_and_fractional_epoch(self):
        cum=np.tile(np.arange(145,dtype=float),(2,1))
        score=q.exact_greedy(cum,np.ones(2),np.array([0,1]),0,0)
        np.testing.assert_array_equal(score(np.array([0,1]),np.array([1,0]),0),[143,143])
        # Legacy floor+1 at exact boundary excludes one extra bin.
        self.assertEqual(cum[0,-1]-cum[0,2],142)
        scorelag=q.exact_greedy(cum,np.ones(2),np.array([0,1]),0,28)
        np.testing.assert_array_equal(scorelag(np.array([0,1]),np.array([1,0]),0),[115,115])

    def test_all_warps_preserve_prefix_endpoint_and_untreated(self):
        cum=np.vstack([np.arange(145.)**2,np.arange(145.)*2,np.zeros(145)])
        kd=np.array([8,144,1000000])
        for shape in q.SHAPES:
            out,changed=q.warp_paths(cum,kd,shape)
            np.testing.assert_array_equal(changed,[0])
            np.testing.assert_array_equal(out[:,-1],cum[:,-1])
            np.testing.assert_array_equal(out[0,:9],cum[0,:9])
            np.testing.assert_array_equal(out[1:],cum[1:])
            self.assertTrue((np.diff(out,axis=1)>=0).all())
        front,_=q.warp_paths(cum,kd,"front_loaded")
        back,_=q.warp_paths(cum,kd,"back_loaded")
        self.assertGreater(front[0,30],cum[0,30]);self.assertLess(back[0,30],cum[0,30])

    def test_corrected_shape_identity(self):
        rng=np.random.default_rng(2)
        cum=np.cumsum(np.column_stack([np.zeros(3),rng.random((3,144))]),axis=1)
        out,_=q.warp_paths(cum,np.array([1,50,143]),"corrected")
        np.testing.assert_array_equal(out,cum)

    def test_reject_nonmonotone(self):
        cum=np.zeros((1,145));cum[0,10]=2
        with self.assertRaises(AssertionError):q.warp_paths(cum,np.array([8]),"corrected")

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"result.json";q.write_json(p,{"value":1})
            with self.assertRaises(FileExistsError):q.write_json(p,{"value":2})

    def test_legacy_simulation_parity_nonboundary(self):
        # A standalone oracle audit against actual credited values. On fractional ages
        # floor+1 equals ceil and both rules must have bit-identical histories/values.
        cum=np.tile(np.arange(145,dtype=float),(4,1))*np.arange(1,5)[:,None]
        created=np.array([1,17,50,100]);rho=np.full(4,.461);T0=0
        old=lambda i,k,e:rho[i]*(cum[i,-1]-cum[i,np.minimum(k+1,144)])
        new=q.exact_greedy(cum,rho,created,T0,0)
        value=lambda i,k:rho[i]*(cum[i,-1]-cum[i,k])
        a=q.legacy.simulate(old,value,np.zeros(4,dtype=int),created,150,0,4,0,9)
        b=q.legacy.simulate(new,value,np.zeros(4,dtype=int),created,150,0,4,0,9)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1],b[1])


if __name__=="__main__":unittest.main()
