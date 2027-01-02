"""Independent deterministic numerical checks of supplementary diagnostics."""
import unittest
from types import SimpleNamespace
import numpy as np
from acceptance_effects_post_v2 import identity_terms, concentration, primary_diagnostics, moments, predisplay


class PostAuditChecks(unittest.TestCase):
    def test_signed_reuse_and_cancellation(self):
        target, donor, net = identity_terms(np.array([0, 1]), np.array([[1], [0]]),
                                            np.array([3., 5.]), np.array([[7.], [-3.]]), np.ones(2), 2)
        np.testing.assert_array_equal(target, [3., 5.])
        np.testing.assert_array_equal(donor, [-3., 7.])
        np.testing.assert_array_equal(net, [0., 12.])
        self.assertEqual(concentration(net, 12.)['contribution_removal_min'], 0.)

    def test_nonfinite_and_denominator_failures(self):
        self.assertEqual(moments(np.ones(2), np.array([1., np.inf]))['status'], 'unsupported_empty_or_nonfinite')
        self.assertEqual(moments(np.ones(2), -np.ones(2))['ratio_status'], 'unsupported_denominator')

    def test_predisplay_panel_metadata_and_strict_calendar_integration(self):
        n = 80
        cum = np.tile(np.arange(145), (n, 1))
        p = SimpleNamespace(cum0=cum, logfol=np.zeros(n), group=np.array(['treated']*20+['untreated']*60),
                            flag_h=np.ones(n)/4)
        p.at = lambda rows, ages: (rows[:, None], None, None, None)
        pairs = {}
        for tag, offset in [('treated', 0), ('placebo', 20)]:
            pairs[tag+'_rows'] = np.arange(offset, offset+20)
            pairs[tag+'_ages'] = np.full(20, 20)
            pairs[tag+'_rank'] = np.arange(20.)
            pairs[tag+'_velocity'] = -np.arange(20.)
        fitted = {'model': SimpleNamespace(predict=lambda x: np.zeros(len(x))), 'smear': 1.}
        result = predisplay(p, pairs, fitted, np.ones(n, int), np.full(n, 1704067200), np.arange(n))
        for back in ('4', '8'):
            self.assertEqual(result[back]['treated']['matching_support']['retained_n'], 20)
            self.assertAlmostEqual(result[back]['treated']['onehour_gbm_corrected']['mean_residual'], 0.)
        self.assertTrue(hasattr(p, 'ids'))

    def test_monthly_conservation_identity_draw_pairing_and_bounds(self):
        pairs = {}
        created = np.r_[np.full(10, 1704067200), np.full(10, 1706745600), np.full(20, 1704067200)]
        for tag, offset in [('treated', 0), ('placebo', 20)]:
            rows = np.arange(offset, offset+20)
            pairs[tag+'_rows'] = rows
            pairs[tag+'_matches'] = np.tile(np.arange(20, 40), (20, 1))
            pairs[tag+'_observed'] = np.zeros(20)
            pairs[tag+'_rank'] = -np.arange(20.)
            pairs[tag+'_velocity'] = np.arange(20.)
            for name in ('log_gbm', 'linear', 'poisson'):
                pairs[tag+'_'+name+'_mt'] = np.r_[-2., np.full(19, 2.)]
                pairs[tag+'_'+name+'_residual'] = np.zeros((20, 20))
        summary, sensitivity = primary_diagnostics(pairs, np.arange(40), created)
        for name in ('log_gbm', 'linear', 'poisson'):
            rec = summary[name]['treated']
            self.assertAlmostEqual(sum(m['global_selection_contribution'] for m in rec['monthly'].values()), rec['point'])
            self.assertAlmostEqual(rec['leverage']['net_actual_identity']['sum'], rec['point'])
            self.assertAlmostEqual(rec['leverage']['net_creation_week']['sum'], rec['point'])
            bounded = rec['nonnegative_counterfactual_sensitivity']
            self.assertEqual(bounded['affected_n'], 1)
            self.assertAlmostEqual(bounded['contrast_change'], 1.)
        for tag in ('treated', 'placebo'):
            self.assertEqual(sensitivity['individual']['log_gbm/'+tag], sensitivity['individual']['linear/'+tag])


if __name__ == '__main__': unittest.main()
