import unittest
import numpy as np
from research_cross_source_v6 import metrics,RULES,stream,tie_ranks
from core import Cascades
class Tests(unittest.TestCase):
    def test_oracle_normalizer_and_direct_contrast(self):
        y=np.arange(1,21,dtype=float);sc={r:y.copy() for r in RULES};sc['full_terminal']=-y
        a,m,b=metrics(sc,y,tie_ranks(np.arange(20)),np.arange(20)[None,:])
        np.testing.assert_array_equal(a[0,:,RULES.index('full_remaining')],np.ones(3))
        self.assertEqual(m[0,1,RULES.index('full_remaining')],19.5)
        ir,iv,ia=map(RULES.index,('full_remaining','full_terminal','age_velocity'))
        np.testing.assert_allclose((a[:,:,ir]-a[:,:,iv])-(a[:,:,ir]-a[:,:,ia]),a[:,:,ia]-a[:,:,iv])
    def test_shared_ties_and_boot_duplicates(self):
        y=np.arange(20,dtype=float);sc={r:np.zeros(20) for r in RULES};ix=np.r_[np.arange(10),np.arange(10)][None,:]
        a,m,b=metrics(sc,y,tie_ranks(np.arange(20)),ix)
        np.testing.assert_array_equal(a[:,:,0],a[:,:,-1]);self.assertTrue(np.isfinite(a).all())
    def test_rng_namespaces(self):
        self.assertFalse(np.array_equal(stream(0,0,1,0).integers(0,100000,20),stream(0,0,0,1).integers(0,100000,20)))
        np.testing.assert_array_equal(stream(1,1,39,0).random(20),stream(1,1,39,0).random(20))
    def test_prefix_invariance(self):
        c=object.__new__(Cascades);c.n=2;c.t=np.array([1.,5.,20.,30.,2.,6.,18.,40.]);c.off=np.array([0,4,8]);c.V=np.array([4.,4.])
        x=c.features(np.array([10.,10.]),5)[0];c.t=np.array([1.,5.,21.,300.,2.,6.,22.,400.])
        np.testing.assert_array_equal(x,c.features(np.array([10.,10.]),5)[0])
    def test_zero_oracle_explicit(self):
        sc={r:np.zeros(20) for r in RULES};a,m,b=metrics(sc,np.zeros(20),np.arange(20),np.arange(20)[None,:])
        self.assertTrue(np.isnan(a).all());self.assertTrue((b==0).all())
if __name__=='__main__':unittest.main()
