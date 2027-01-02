"""Numerical invariants for the prespecified joint diagnostic; no real-data refit.

Run from artifact/code: python -B -m unittest -v test_joint_diagnostics
"""
import unittest

import numpy as np

from revision_joint import (
    block_contributions,
    common_deciles,
    eligibility,
    range_summary,
    rank_deciles,
    slope_summary,
    stable_order,
)


class JointDiagnosticChecks(unittest.TestCase):
    def test_stable_ties_and_group_specific_rank_deciles(self):
        np.testing.assert_array_equal(stable_order([2., 4., 4., -1.]), [1, 2, 0, 3])
        # Ties preserve original order; they are not broken afresh in each draw.
        np.testing.assert_array_equal(rank_deciles(np.ones(20)), np.repeat(np.arange(10), 2))
        decreasing = np.arange(20., 0., -1.)
        np.testing.assert_array_equal(rank_deciles(decreasing), np.repeat(np.arange(10), 2))

    def test_common_threshold_ties_and_empty_cells_are_preserved(self):
        # Negative-score thresholds are ascending. Repeated edges retain an empty cell.
        edges = np.array([1., 1., 2.])
        bins = common_deciles(np.array([0., -1., -1.5, -2., -3.]), edges)
        np.testing.assert_array_equal(bins, [0, 2, 2, 3, 3])
        self.assertEqual(np.bincount(bins, minlength=4)[1], 0)

    def test_contributions_reconstruct_signed_direct_statistics(self):
        # Posts 0 and 2 occur as targets and donors; post 1 is a reused donor.
        targets = np.array([0, 2])
        donors = np.array([[1, 2], [1, 0]])
        target_num = np.array([5., 7.])
        target_den = np.array([10., 20.])
        residuals = np.array([[-2., 6.], [4., -8.]])
        weights = np.array([[1., 1., .5], [1., -1., -.5]])
        blocks = np.array([0, 1, 0])
        num, den = block_contributions(
            targets, donors, target_num, target_den, residuals, weights, blocks, 2
        )
        # Hand-computed identity-attached block contributions, including signed residuals.
        np.testing.assert_allclose(num, [[11., 5., 2.5], [1., -3., -1.5]])
        np.testing.assert_allclose(den, [[29., -3., -1.5], [1., -3., -1.5]])
        np.testing.assert_allclose(num.sum(axis=0), weights.T @ np.array([7., 5.]))
        np.testing.assert_allclose(den.sum(axis=0), weights.T @ np.array([12., 18.]))

    def test_target_and_donor_roles_receive_same_identity_weight(self):
        # Post 1 is a placebo target and the donor for another placebo target.
        num, _ = block_contributions(
            np.array([0, 1]), np.array([[1], [2]]),
            np.array([2., 5.]), np.array([4., 6.]),
            np.array([[7.], [-3.]]), np.ones((2, 1)), np.array([0, 1, 2]), 3
        )
        np.testing.assert_allclose(num[:, 0], [2., 12., -3.])
        multiplicity = np.array([2., 3., 4.])
        value = float(multiplicity @ num[:, 0])
        # The target term 5 and donor residual 7 of actual post 1 both get weight 3.
        self.assertEqual(value, 2 * 2 + 3 * (5 + 7) + 4 * (-3))

    def test_shared_donor_cancels_in_joint_but_not_independent_draws(self):
        blocks = np.array([0, 1, 2])
        a, _ = block_contributions(
            np.array([0]), np.array([[2]]), np.array([3.]), np.array([10.]),
            np.array([[7.]]), np.ones((1, 1)), blocks, 3
        )
        b, _ = block_contributions(
            np.array([1]), np.array([[2]]), np.array([1.]), np.array([20.]),
            np.array([[7.]]), np.ones((1, 1)), blocks, 3
        )
        shared = np.array([[1., 1., 1.], [1., 1., 3.], [1., 1., 0.]])
        paired = (shared @ a - shared @ b)[:, 0]
        np.testing.assert_allclose(paired, [2., 2., 2.])
        # Independent group draws spuriously destroy this common-donor cancellation.
        independent = (shared @ a - shared[::-1] @ b)[:, 0]
        self.assertGreater(np.ptp(independent), 0.)
        np.testing.assert_allclose(range_summary(2., paired)['percentile_sensitivity_range'], [2., 2.])

    def test_slope_and_direct_difference_are_evaluated_draw_by_draw(self):
        x = np.arange(1., 6.)
        den = np.full(5, 10.)
        den_draws = np.tile(den, (4, 1))
        treated_slopes = np.array([1., 2., 3., 4.])
        placebo_slopes = np.array([1., -1., 2., 0.])
        tnum = den_draws * (.1 + treated_slopes[:, None] * x[None, :] / 100)
        pnum = den_draws * (.2 + placebo_slopes[:, None] * x[None, :] / 100)
        tpoint, tdraws, tv = slope_summary(den * (.1 + x / 100), den, tnum, den_draws, np.ones(5))
        ppoint, pdraws, pv = slope_summary(den * (.2 + .5 * x / 100), den, pnum, den_draws, np.ones(5))
        self.assertAlmostEqual(tpoint, 1.)
        self.assertAlmostEqual(ppoint, .5)
        np.testing.assert_allclose(tdraws, treated_slopes, atol=1e-12)
        np.testing.assert_allclose(pdraws, placebo_slopes, atol=1e-12)
        joint = range_summary(tpoint - ppoint, tdraws - pdraws, tv & pv)
        np.testing.assert_allclose(joint['percentile_sensitivity_range'], np.quantile([0., 3., 1., 4.], [.025, .975]))
        independent_endpoints = np.quantile(tdraws, [.025, .975]) - np.quantile(pdraws, [.975, .025])
        self.assertFalse(np.allclose(joint['percentile_sensitivity_range'], independent_endpoints))

    def test_empty_required_stratum_is_unsupported_without_renumbering(self):
        point, draws, valid = slope_summary(
            np.ones(5), np.ones(5), np.ones((3, 5)), np.ones((3, 5)), [1, 1, 0, 1, 1]
        )
        self.assertIsNone(point)
        summary = range_summary(point, draws, valid)
        self.assertEqual(summary['status'], 'unsupported_or_invalid')
        self.assertIsNone(summary['percentile_sensitivity_range'])

    def test_any_nonpositive_denominator_draw_invalidates_range(self):
        den_draws = np.ones((3, 5))
        den_draws[1, 2] = 0.
        den_draws[2, 3] = -1.
        point, draws, valid = slope_summary(
            np.ones(5), np.ones(5), np.ones((3, 5)), den_draws, np.ones(5)
        )
        np.testing.assert_array_equal(valid, [True, False, False])
        summary = range_summary(point, draws, valid)
        self.assertEqual(summary['invalid_draws'], 2)
        self.assertIsNone(summary['percentile_sensitivity_range'])
        self.assertEqual(summary['status'], 'unsupported_or_invalid')
        bad_point, _, _ = slope_summary(
            np.ones(5), np.array([0., 1., 1., 1., 1.]),
            np.ones((3, 5)), np.ones((3, 5)), np.ones(5)
        )
        self.assertIsNone(bad_point)

    def test_nonfinite_point_or_draw_never_gets_supported_range(self):
        for point in [None, np.nan, np.inf, -np.inf]:
            with self.subTest(point=point):
                summary = range_summary(point, np.array([1., 2., 3.]))
                self.assertIsNone(summary['point'])
                self.assertIsNone(summary['percentile_sensitivity_range'])
                self.assertEqual(summary['status'], 'unsupported_or_invalid')
        summary = range_summary(2., np.array([1., np.nan, 3.]))
        self.assertEqual(summary['invalid_draws'], 1)
        self.assertIsNone(summary['percentile_sensitivity_range'])

    def test_eligibility_reports_overlapping_reasons_and_no_pool_expansion(self):
        # Three donors are flagged at bin 1; the fourth is not flagged until bin 10.
        flag_bin = np.array([1, 1, 1, 10, 0, 4, 1, 1])
        targets = np.array([4, 5, 6, 7])
        ages = np.array([0, 2, 1, 10])
        keep, audit = eligibility(targets, ages, flag_bin, np.array([0, 1, 2, 3]), count=2)
        np.testing.assert_array_equal(keep, [False, False, True, True])
        self.assertEqual(audit['n_retained'], 2)
        self.assertEqual(audit['n_excluded_union'], 2)
        self.assertEqual(audit['matching_age_below_one'], 1)
        self.assertEqual(audit['target_not_yet_flagged'], 1)
        self.assertEqual(audit['fewer_than_K_plus_one_eligible_donors'], 1)
        self.assertTrue(audit['exclusion_reason_counts_overlap'])
        # Only 3 donors exist at age 1: asking for K+1=4 must reject, never widen.
        keep, audit = eligibility(np.array([6]), np.array([1]), flag_bin, np.array([0, 1, 2, 3]), count=3)
        self.assertFalse(keep[0])
        self.assertEqual(audit['minimum_eligible_donors'], 3)


if __name__ == '__main__':
    unittest.main()
