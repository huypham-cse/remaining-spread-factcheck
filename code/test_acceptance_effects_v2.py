import unittest
from types import SimpleNamespace
import numpy as np
from acceptance_effects_v2 import age_rows, roles, selection, standardize, match_calendar, diagnostics

class EffectsChecks(unittest.TestCase):
    def test_roles_and_ages(self):
        eligible=np.arange(100);a,b,c=roles(eligible,20261106)
        self.assertEqual((len(a),len(b),len(c)),(40,40,20))
        self.assertEqual(len(set(a)&set(b)),0)
        flag=np.arange(100)+1;rr,kk=age_rows(a,flag,20261109)
        self.assertTrue(np.all(kk>=flag[rr]));self.assertTrue(np.all(kk<=143))
        with self.assertRaises(ValueError): age_rows(np.array([0]),np.array([144]),1)
    def test_tie_and_selection(self):
        w,k=selection(np.ones(20),.1)
        np.testing.assert_array_equal(np.flatnonzero(w),[0,1]);self.assertEqual(k,2)
    def test_mean_one_and_mass(self):
        month=np.r_[np.zeros(40,int),np.ones(40,int)]
        tr=np.r_[np.arange(30),np.arange(40,60)]
        pr=np.r_[np.arange(20),np.arange(40,70)]
        t,p,w,a=standardize(tr,np.full(50,8),pr,np.full(50,8),month)
        self.assertTrue(t.all() and p.all());self.assertAlmostEqual(w.mean(),1)
        self.assertAlmostEqual(w[:20].sum()/w.sum(),.6)
        self.assertTrue(a['weight_support_gate'])
    def test_calendar_never_falls_back_or_self(self):
        n=25;cum=np.tile(np.arange(145),(n,1));p=SimpleNamespace(cum0=cum,logfol=np.zeros(n),ids=np.arange(n))
        flag=np.ones(n,int);created=np.zeros(n,int);created[-1]=100*86400
        good,mm,_,a=match_calendar(p,np.arange(n),np.array([0,24]),np.array([8,8]),flag,created,7)
        self.assertEqual(good.tolist(),[True,False]);self.assertNotIn(0,mm[0]);self.assertNotIn(24,mm[0])
        np.testing.assert_array_equal(mm[0],np.arange(1,21))
    def test_poisson_zero_domain(self):
        result=diagnostics(np.zeros(20),np.zeros(20),np.ones(20),np.arange(20),np.arange(20))
        self.assertEqual(result['all']['poisson_deviance_domain_invalid'],0)
        self.assertEqual(result['all']['mean_poisson_deviance'],0)

if __name__=='__main__': unittest.main()
