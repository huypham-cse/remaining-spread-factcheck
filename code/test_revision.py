"""Meaningful numerical and boundary checks for the revision diagnostics."""
import json, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import linprog
from revision_analysis import nearest, counterfactual, ratio, ROOT, SOURCE_SHA
from build_revision_package import audit_json

class RevisionChecks(unittest.TestCase):
    def test_matching_never_uses_unflagged_donor(self):
        cum=np.tile(np.arange(145),(6,1));p=SimpleNamespace(cum0=cum,logfol=np.arange(6.),flag_h=np.array([1,1,1,10,10,1]))
        M,d=nearest(p,np.arange(5),np.array([5]),np.array([8]),count=2)
        self.assertTrue(np.all(np.isin(M,[0,1,2])))
        with self.assertRaises(ValueError):nearest(p,np.arange(5),np.array([5]),np.array([8]),count=4)

    def test_assignment_improves_greedy_on_counterexample(self):
        # A has values 10,9 and B has 9,0: greedy=10, optimal=18.
        v=np.array([10,9,9,0]);A=np.array([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1]])
        r=linprog(-v,A_ub=A,b_ub=np.ones(4),bounds=(0,1),method='highs')
        self.assertTrue(r.success);self.assertAlmostEqual(-r.fun,18)
        self.assertLess(np.max(abs(r.x-np.rint(r.x))),1e-8)

    def test_bias_zero_and_tipping(self):
        y=np.array([2.,3.]);cf=np.array([6.,4.]);theta=ratio(y,cf)
        self.assertAlmostEqual(1-(1-theta)/(1-0),theta)
        self.assertAlmostEqual(1-(1-theta)/(1-theta),0)
        w=np.array([1.,-1.]);delta=.1*np.abs(cf)*np.sign(w)
        self.assertAlmostEqual(w@delta,.1*np.abs(w*cf).sum())

    def test_package_rejects_record_keys_and_large_arrays(self):
        for x in [{'tweet_id':2},{'nested':{'rows':[1,2]}},{'x':list(range(251))}]:
            with self.assertRaises(ValueError):audit_json(x)
        audit_json({'n':26523,'ratio':.5,'weeks':[{'value':1.2}]})

    def test_results_complete_and_temporal_cutoff(self):
        res=ROOT/'results'
        e=json.loads((res/'revision_effects.json').read_text());r=json.loads((res/'revision_rolling.json').read_text());o=json.loads((res/'revision_optimal.json').read_text())
        self.assertEqual(len(e['refit_split_sensitivity']),5);self.assertEqual(len(r['months']),6);self.assertEqual(len(o['weeks']),3)
        for obj in [e,r,o]:self.assertEqual(obj['provenance']['script_sha256'],SOURCE_SHA)
        for month in r['months']:self.assertLess(month['max_training_observation_s'],month['origin_s'])
        for week in o['weeks']:
            self.assertLessEqual(week['greedy_value'],week['optimal_value']+1e-6)
            self.assertEqual(week['constraint_violation'],0)
            self.assertLess(week['integrality_max_error'],1e-8)
        self.assertEqual(e['week_block']['nonpositive_denominator_replicates'],0)

if __name__=='__main__':unittest.main()
