import unittest
import numpy as np
import research_queue_features_v6 as r
from x_experiment import Panel

class Tests(unittest.TestCase):
    def test_exact_legacy_training_ages(self):
        class Capture:
            def __init__(self):self.flag_h=np.array([0,.01,1.25,35.9]);self.seen=None
            def at(self,rows,k):
                self.seen=(rows,k);return np.zeros((len(rows),11)),np.zeros(len(rows)),np.zeros(len(rows)),np.zeros(len(rows))
        for seed in (0,1,2):
            p=Capture();rows=np.arange(4);r.q.legacy.training_rows(p,rows,np.random.default_rng(r.q.CFG['seed']+seed))
            rr,k=r.sampling(rows,p.flag_h,seed)
            np.testing.assert_array_equal(rr,p.seen[0]);np.testing.assert_array_equal(k,p.seen[1])
    def test_exact_feature_subset_and_future_invariance(self):
        counts=np.random.default_rng(8).integers(0,7,(7,144));cum=np.column_stack([np.zeros(7),np.cumsum(counts,axis=1)])
        for k in (1,2,4,8,132,143):
            last=r.lastnz(cum);full=r.q.legacy.features(cum,last,np.arange(7),np.zeros(7),k)
            np.testing.assert_array_equal(r.reduced_features(cum,k),full[:,[1,3]])
            changed=cum.copy();changed[:,k+1:]+=100000
            np.testing.assert_array_equal(r.reduced_features(cum,k),r.reduced_features(changed,k))
        with self.assertRaises(ValueError):r.reduced_features(cum,0)
    def test_compact_features_equal_original_panel(self):
        counts=np.random.default_rng(15).integers(0,4,(6,144));cum=np.column_stack([np.zeros(6),np.cumsum(counts,axis=1)]).astype(np.uint32)
        last=r.lastnz(cum);fol=np.arange(6)*5.;verified=np.arange(6)%2
        p=object.__new__(Panel);p.cum0=cum.astype(np.int64);p.lastnz0=last.astype(np.int64);p.logfol=np.log1p(fol);p.verified=verified
        c=r.CompactPanel(cum,last,np.arange(6),np.repeat('untreated',6),np.zeros(6),np.arange(6),fol,verified)
        rows=np.array([0,1,1,3,4,5]);age=np.array([1,2,17,63,132,143])
        xx,_,vel,_=c.prefix(rows,age);old,_,oldv,oldr=p.at(rows,age)
        np.testing.assert_array_equal(xx,old);np.testing.assert_array_equal(vel,oldv);np.testing.assert_array_equal(c.remaining(rows,age),oldr)
    def test_bin0_reachable_and_aligned_credit(self):
        seen=[];credits=[]
        def score(i,k,e):seen.extend(k.tolist());return np.zeros(len(i))
        def val(i,k):credits.extend(k.tolist());return np.ones(len(i))
        r.q.legacy.simulate(score,val,np.array([0]),np.array([100]),2,0,2,0,42)
        self.assertIn(0,seen);self.assertIn(1,credits);self.assertNotIn(144,seen)
        seen.clear();credits.clear()
        r.q.legacy.simulate(score,val,np.array([0]),np.array([0]),1,0,1,0,42)
        self.assertEqual(seen,[1]);self.assertEqual(credits,[1])
    def test_horizon_and_partial_hour(self):
        cum=np.zeros((2,145));cum[:,1]=[2,3];cum[:,2:]=cum[:,1,None]
        np.testing.assert_allclose(np.expm1(r.reduced_features(cum,1)[:,1]),[2,3])
        np.testing.assert_array_equal(r.horizon_scores(np.array([4.,8.]),np.array([4,140])),[140,8])
    def test_unsupported_denominator_and_frontier(self):
        rec=r.range_rec(1.,np.array([1.,np.nan,np.inf]));self.assertEqual(rec['status'],'unsupported');self.assertIsNone(rec['conditional_week_range']);self.assertEqual(rec['invalid_draws'],2)
        self.assertEqual(r.first_attained([.02,.05,.1],[10,18,15],16),.05)
        self.assertIsNone(r.first_attained([.02,.05],[10,18],20))
    def test_week_month_conservation(self):
        n=10000;wk=r.q.legacy.week_of(n);months=(np.arange(n)*900).astype('datetime64[s]').astype('datetime64[M]');_,mi=np.unique(months,return_inverse=True)
        x=np.random.default_rng(1).random(n)
        self.assertAlmostEqual(np.bincount(wk,weights=x).sum(),np.bincount(mi,weights=x).sum(),places=10)

if __name__=='__main__':unittest.main()
