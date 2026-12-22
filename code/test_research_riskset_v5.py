import unittest
import numpy as np
import pandas as pd
import research_riskset_v5 as r


class IncidentRiskSetTests(unittest.TestCase):
    def test_competing_new_proposal_is_not_deferral(self):
        d=np.array([2.1,2.1,2.1,2.25,2.26,np.nan])
        written=np.array([1.,2.05,np.nan,2.,1.,np.nan])
        a=r.actions(d,written,np.array([False,False,True,False,False,False]),2.)
        np.testing.assert_array_equal(a,[1,2,3,1,0,0])

    def test_unknown_proposal_cannot_force_new_arm(self):
        # A known existing earliest-helpful note establishes availability despite another missing time.
        np.testing.assert_array_equal(r.actions([2.1,2.1],[1.,2.05],[True,True],2.),[1,3])

    def test_no_future_never_display_requirement(self):
        np.testing.assert_array_equal(r.eligible([1,1,1,3],[2.,4.,np.nan,np.nan],[1,1,1,1],2.),[False,True,True,False])

    def test_fixed_followup_and_available_prefix(self):
        self.assertEqual(r.KGRID[0],8);self.assertEqual(r.KGRID[-1],119)
        self.assertEqual(r.KGRID[-1]/4+.25+6,36.)
        c=np.array([[1,2,3,4,5,6,7,8,100,100]],np.int32)
        x,v=r.baseline_features(c,np.array([8]),np.array([1.]),np.array([1704067200]),np.zeros((1,4)))
        changed=c.copy();changed[:,8:]=10000
        xx,vv=r.baseline_features(changed,np.array([8]),np.array([1.]),np.array([1704067200]),np.zeros((1,4)))
        np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(v,vv)
        self.assertEqual(x.shape,(1,len(r.FEATURES)));self.assertEqual(v[0],26.)

    def test_proposal_history_uses_past_only(self):
        notes=pd.DataFrame({'tweet_id':[1,1,1],'proposal_age':[1.,2.,2.1],
            'note_classification':[r.MIS,r.MIS,'other']})
        x=r.proposal_features(notes,np.array([1]),np.array([8]))
        np.testing.assert_allclose(x[0],[np.log1p(2),np.log1p(2),np.log1p(1),0.])

    def test_fold_is_post_identity_function(self):
        ids=np.array([10,20,30,40,50,60]);f=r.fold_assign(ids)
        np.testing.assert_array_equal(f,r.fold_assign(ids));self.assertEqual(set(f),set(range(5)))

    def test_weighted_calibration_and_fixed_ties(self):
        sc=np.array([4.,4.,3.,2.]);tie=np.array([.9,.1,.4,.3]);w=np.array([50.,1.,1.,1.])
        b=r.weighted_boundary(sc,tie,w,.1);selected=r.selected(sc,tie,b)
        self.assertTrue(selected[1]);self.assertEqual(float(w[selected].sum()/w.sum()),b['calibration_mass'])
        np.testing.assert_array_equal(r.key_uniform([1,2],[8,8],1),r.key_uniform([1,2],[8,8],1))

    def test_all_competing_actions_use_full_probabilities(self):
        e=np.array([[.8,.1,.1,0],[.7,.2,.1,0],[.8,.15,.05,0]])
        out=r.support(np.array([1,2,3]),np.array([0,1,2]),e,np.array([.02,1,1]))
        self.assertAlmostEqual(out['A1_max_inverse_propensity'],5.)
        self.assertFalse(out['gate_pass']);self.assertEqual(out['sample_actions'],[1,1,1,0])
        e[0,1]=0
        self.assertEqual(r.support(np.array([1,2,3]),np.array([0,1,2]),e,np.array([.02,1,1]))['status'],'unsupported_nonpositive_or_nonfinite_probabilities')


if __name__=='__main__':unittest.main()
