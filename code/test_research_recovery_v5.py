import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
import research_recovery_v5 as recovery


def toy_panel(n=40):
    counts = np.tile(np.arange(144)%5, (n, 1))
    cum = np.column_stack([np.zeros(n, int), np.cumsum(counts, axis=1)])
    last = np.zeros(cum.shape, np.uint8)
    for k in range(1, 145): last[:, k] = np.where(counts[:, k-1]>0, k, last[:, k-1])
    return recovery.CompactPanel(cum, last, np.arange(n), np.full(n, 'untreated'),
                                  np.full(n, .25), np.zeros(n, np.int64), np.arange(n), np.zeros(n))


class RecoveryChecks(unittest.TestCase):
    def test_compact_prefix_matches_received_features(self):
        from x_experiment import Panel
        from x_effects import match_features
        p = toy_panel()
        old = Panel.__new__(Panel)
        old.cum0, old.lastnz0, old.logfol, old.verified = p.cum, p.last, p.logfol, p.verified
        rows = np.array([0, 1, 2, 3, 4, 5, 6])
        ages = np.array([1, 2, 4, 8, 23, 100, 143])
        xx, mm, vel, _ = p.prefix(rows, ages)
        original = old.at(rows, ages)
        np.testing.assert_array_equal(xx, original[0])
        np.testing.assert_array_equal(vel, original[2])
        np.testing.assert_array_equal(mm, match_features(p.cum, rows, ages, p.logfol))

    def test_prefix_invariant_to_target_future_outcomes(self):
        p = toy_panel()
        rows, ages = np.array([0, 1]), np.array([8, 24])
        expected = p.prefix(rows, ages)
        for r, age in zip(rows, ages): p.cum[r, age+1:] += 100000
        actual = p.prefix(rows, ages)
        for a, b in zip(expected, actual): np.testing.assert_array_equal(a, b)

    def test_roles_and_late_age_exclusion(self):
        role = recovery.split_roles(np.arange(101), 20261130)
        self.assertEqual([len(role[k]) for k in ('R', 'N', 'D', 'Q', 'E')], [20, 20, 40, 10, 11])
        self.assertEqual(len(np.unique(np.concatenate(list(role.values())))), 101)
        flag = np.array([1, 8, 132, 133, 143])
        age = recovery.fixed_target_ages(np.arange(5), flag, 5)
        self.assertTrue(np.all(age[:3] >= np.maximum(8, flag[:3])))
        self.assertTrue(np.all(age[:3] <= 132))
        np.testing.assert_array_equal(age[3:], [-1, -1])
        with self.assertRaises(ValueError): recovery.sampled_training(np.array([0]), np.array([144]), 1)

    def test_calendar_support_ties_and_no_fallback(self):
        p = toy_panel()
        p.created[36] = 100*86400
        keep, mm, audit = recovery.strict_matches(p, np.arange(35), np.array([35, 36]), np.array([8, 8]))
        np.testing.assert_array_equal(keep, [0])
        # History identical; follower feature makes targets' nearest donors the highest follower rows.
        self.assertNotIn(35, mm[0])
        self.assertEqual(audit['excluded_n'], 1)
        self.assertTrue(np.all(np.abs(p.created[mm]-p.created[35])<=28*86400))
        with self.subTest('at least21 required'):
            keep, _, _ = recovery.strict_matches(p, np.arange(20), np.array([35]), np.array([8]))
            self.assertEqual(len(keep), 0)

    def test_effect_grid_bias_identity_and_constant_true_gradient(self):
        y0 = np.arange(1., 101.)
        b = np.sin(y0)*3
        w = np.r_[np.full(10, .1), np.zeros(80), np.full(10, -.1)]
        z = np.linspace(-2, 2, 100)
        bins = np.arange(100)//10
        for scene in recovery.SCENES:
            tau = recovery.effect_fraction(scene, z)*y0
            estimated = y0+b-(y0-tau)
            self.assertAlmostEqual(float(w@estimated-w@tau), float(w@b))
            if scene in ('null', 'constant'):
                self.assertAlmostEqual(recovery.slope(tau, y0, bins)['point_pp_per_bin'], 0.)

    def test_actual_identity_cancellation(self):
        t, d, c = recovery.construction_terms(np.array([0, 1]), np.array([[1], [0]]),
            np.array([3., 5.]), np.array([[7.], [-3.]]), np.zeros(2), np.ones(2), 2)
        np.testing.assert_array_equal(t, [3., 5.])
        np.testing.assert_array_equal(d, [-3., 7.])
        np.testing.assert_array_equal(c, [0., 12.])

    def test_generated_assignment_ipw_aipw_exact_expectation_and_variance(self):
        y0, y1 = np.array([5., 8., 2.]), np.array([1., 4., 2.])
        e = np.array([.2, .5, .8])
        m0, m1 = np.array([2., 20., 6.]), np.array([-5., 3., 1.])
        w = np.array([.5, -.5, 0.])
        mean = np.zeros(2); second = np.zeros(2)
        truth = float(w@(y0-y1))
        for aa in itertools.product((False, True), repeat=3):
            a = np.asarray(aa)
            probability = np.prod(np.where(a, e, 1-e))
            observed = np.where(a, y1, y0)
            vals = np.array([w@s for s in recovery.benefit_scores(a, observed, e, m0, m1)])
            mean += probability*vals; second += probability*vals**2
        np.testing.assert_allclose(mean, truth, atol=1e-13)
        differences = [-y1/e-y0/(1-e), -(y1-m1)/e-(y0-m0)/(1-e)]
        expected_variance = [np.sum(w*w*e*(1-e)*d*d) for d in differences]
        np.testing.assert_allclose(second-mean**2, expected_variance, atol=1e-12)

    def test_truth_gate_and_immutable_failures(self):
        p = toy_panel()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(RuntimeError): recovery.audit_matching(p, {}, {}, 'Q', root)
            (root/'E-prediction-seal.json').write_text('{}')
            with self.assertRaises(RuntimeError): recovery.audit_matching(p, {}, {}, 'E', root)
            path = root/'failure.json'
            recovery.write(path, {'estimate': np.inf})
            self.assertIn('unsupported_fields', path.read_text())
            with self.assertRaises(RuntimeError): recovery.write(path, {'estimate': 1.})

    def test_missing_or_nonpositive_ratio_bins_fail(self):
        ratio = recovery.slope(np.ones(10), np.zeros(10), np.arange(10))
        self.assertIsNone(ratio['point_pp_per_bin'])
        ratio = recovery.slope(np.ones(10), np.ones(10), np.full(10, 9))
        self.assertIsNone(ratio['point_pp_per_bin'])


if __name__ == '__main__': unittest.main()
