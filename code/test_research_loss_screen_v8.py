"""Small numerical/design checks; no actual data loading or model fits."""
import unittest
import numpy as np
import research_loss_screen_v8 as r
from research_queue_features_v6 import sampling
from research_recovery_v5 import CompactPanel


class Tests(unittest.TestCase):
    def test_strict_completion_and_late_flag_eligibility(self):
        group=np.repeat('untreated',7)
        created=np.array([r.SPLIT-36*3600-1,r.SPLIT-36*3600,r.SPLIT-36*3600-1,
                          r.SPLIT-36*3600-1,r.SPLIT,r.END-1,r.END])
        flag=np.array([35.75,1,35.76,-.2,8,8.01,1.])
        train,evaluation=r.masks(group,flag,created)
        np.testing.assert_array_equal(train,[True,False,False,True,False,False,False])
        np.testing.assert_array_equal(evaluation,[False,False,False,False,True,False,False])
        rows=np.flatnonzero(train)
        for seed in r.SEEDS:
            rr,ages=sampling(rows,flag,seed)
            self.assertTrue(np.all(ages<=143))
            self.assertTrue(np.all(ages>=np.maximum(1,np.ceil(flag[rr]*4))))

    def test_evaluation_keeps_zero_count_posts_and_disallows_outcome_filters(self):
        # Eligibility function accepts no count/outcome argument.
        group=np.array(['untreated','untreated','treated','untreated','untreated'])
        flag=np.array([0.,8.,1.,np.nan,-.5]);created=np.full(5,r.SPLIT+1)
        _,evaluation=r.masks(group,flag,created)
        np.testing.assert_array_equal(evaluation,[True,True,False,False,True])

    def test_exact_reduced_prefix_and_future_invariance(self):
        counts=np.random.default_rng(91).integers(0,8,(5,144))
        cum=np.column_stack([np.zeros(5),counts.cumsum(axis=1)]).astype(np.uint32)
        last=np.zeros_like(cum,dtype=np.uint8)
        for k in range(1,145):last[:,k]=np.where(counts[:,k-1]>0,k,last[:,k-1])
        data=CompactPanel(cum,last,np.arange(5),np.repeat('untreated',5),np.zeros(5),np.arange(5),np.zeros(5),np.zeros(5))
        rows=np.arange(5);ages=np.array([1,4,32,80,143])
        x,_,_=r.reduced(data,rows,ages)
        np.testing.assert_array_equal(x,data.prefix(rows,ages)[0][:,[1,3]])
        for row,age in zip(rows,ages):data.cum[row,age+1:]+=100000
        np.testing.assert_array_equal(x,r.reduced(data,rows,ages)[0])

    def test_learner_parameters_and_targets_differ_only_in_loss(self):
        y=np.array([0.,1.,100.])
        for seed in r.SEEDS:
            a,ya=r.model_and_target(seed,'log_squared',y)
            b,yb=r.model_and_target(seed,'raw_poisson',y)
            pa,pb=a.get_params(deep=False),b.get_params(deep=False)
            self.assertEqual(pa.pop('loss'),'squared_error');self.assertEqual(pb.pop('loss'),'poisson')
            self.assertEqual(pa,pb)
            np.testing.assert_array_equal(ya,np.log1p(y));np.testing.assert_array_equal(yb,y)
        with self.assertRaises(ValueError):r.model_and_target(0,'raw_poisson',np.zeros(3))

    def test_top_k_stable_ids_and_minimum_one(self):
        ids=np.array([9,2,5,1]);scores=np.array([7.,7.,3.,0.])
        np.testing.assert_array_equal(r.selected(scores,ids,.5),[1,0])
        np.testing.assert_array_equal(r.selected(scores,ids,.01),[1])
        order=np.array([2,0,3,1])
        np.testing.assert_array_equal(ids[r.selected(scores,ids,.5)],ids[order][r.selected(scores[order],ids[order],.5)])
        with self.assertRaises(ValueError):r.selected(np.array([np.nan]),np.array([1]),.1)

    def test_metrics_true_oracle_denominator_and_zero_oracle(self):
        ids=np.arange(10);y=np.array([100.,50.,0,0,0,0,0,0,0,0]);scores=np.arange(10.)
        m=r.metrics(y,scores,ids)
        self.assertEqual(m['budgets']['0.2']['K'],2)
        self.assertEqual(m['budgets']['0.2']['selected_true_R_sum'],0)
        self.assertEqual(m['budgets']['0.2']['oracle_true_R_sum'],150)
        self.assertEqual(m['budgets']['0.2']['fraction_of_same_budget_true_R_oracle'],0)
        z=r.metrics(np.zeros(10),scores,ids)['budgets']['0.02']
        self.assertIsNone(z['fraction_of_same_budget_true_R_oracle'])
        self.assertEqual(z['normalizer_status'],'undefined_zero_oracle')

    def test_negative_calibration_is_recorded_not_clipped(self):
        c=r.calibration(np.array([0.,10.]),np.array([-2.,6.]))
        self.assertEqual(c['negative_prediction_n'],1)
        self.assertEqual(c['predicted_sum'],4)
        self.assertEqual(c['predicted_over_observed_sum'],.4)

    def test_stage_gate_requires_every_seed_and_guardrail(self):
        def result(primary,guard):
            return {'status':'complete','paired':{'raw_poisson-log_squared':{'0.02':{'oracle_value_difference_pp':primary},'0.1':{'oracle_value_difference_pp':guard}}},
                    'models':{name:{'metrics':{'whole_cohort_calibration':{'negative_prediction_n':0}}} for name in r.MODELS}}
        allgood={str(s):result(.5,-.8) for s in r.SEEDS}
        self.assertTrue(r.gate(allgood)['passed'])
        allgood['2']=result(-.1,.8);self.assertFalse(r.gate(allgood)['passed'])
        allgood['2']=result(.1,-1.01);self.assertFalse(r.gate(allgood)['passed'])
        allgood['2']['status']='failed';self.assertFalse(r.gate(allgood)['passed'])


if __name__=='__main__':unittest.main()
