import unittest
import numpy as np
import research_queue_stress_v5 as s


class MidrankStressTests(unittest.TestCase):
    def test_equal_followers_range_mean_monotonic(self):
        f=np.array([0,0,1,1,1,20,100.]);r=s.rho_midrank(f)
        self.assertEqual(r[0],r[1]);self.assertTrue(np.array_equal(r[2:5],np.repeat(r[2],3)))
        self.assertTrue((np.diff(r)<=0).all());self.assertGreaterEqual(r.min(),.1);self.assertLessEqual(r.max(),.6)
        self.assertAlmostEqual(r.mean(),.35,14)

    def test_permutation_invariant_ID_assignment(self):
        f=np.array([0,7,7,3,0,100.]);ids=np.array([16,10,15,14,12,11]);perm=np.array([4,3,2,0,5,1])
        r=s.rho_midrank(f);rp=s.rho_midrank(f[perm]);np.testing.assert_array_equal(r[perm],rp)
        self.assertEqual(s.assignment_hash(ids,r),s.assignment_hash(ids[perm],rp))

    def test_nonfinite_and_empty_fail(self):
        for f in ([],[0,np.nan],[1,np.inf]):
            with self.assertRaises(ValueError):s.rho_midrank(f)

    def test_actual_factory_credited_boundary_and_rho_score(self):
        cum=np.tile(np.arange(145,dtype=float),(2,1));rho=np.array([.6,.1]);created=np.array([0,1]);idx=np.arange(2);seen=np.array([1,0])
        tabs={k:np.zeros_like(cum) for k in ('pV','pVp','pR','g500','vel','last')};tabs['pR'][:]=np.log(3);tabs['hawkes']={2.:np.zeros_like(cum)}
        scores=s.score_factory(cum,tabs,rho,created,np.zeros(2),0,np.ones(2),2.,500,0)
        np.testing.assert_allclose(scores['greedy_oracle'](idx,seen,0),rho*143,rtol=0,atol=1e-12)
        np.testing.assert_allclose(scores['pred_remaining_x_rho'](idx,seen,0),rho*2,rtol=0,atol=1e-12)
        self.assertNotEqual(scores['greedy_oracle'](idx,seen,0)[0],rho[0]*142)


if __name__=='__main__':unittest.main()
