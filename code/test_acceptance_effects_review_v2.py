"""Independent, model-free regression checks of the reviewed temporal evaluator."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import acceptance_effects_v2 as audit


class IndependentEffectsReview(unittest.TestCase):
    def test_all_evaluation_ventile_reference_is_used(self):
        first = np.r_[np.arange(20), np.arange(20), 1000 + np.arange(20)]
        cum = np.zeros((60, 145), int)
        cum[:, 4] = first
        p = SimpleNamespace(cum0=cum, ids=np.arange(60))
        _, _, meta = audit.placebo(p, np.arange(20), np.arange(20, 40),
                                  np.full(20, 8), np.ones(60, int),
                                  np.zeros(60, int), np.arange(60))
        expected = np.unique(np.quantile(first, np.arange(1, 20) / 20))
        np.testing.assert_array_equal(meta['ventile_edges'], expected)

    def test_positive_infinite_denominator_is_unsupported(self):
        numerator = np.ones(10)
        denominator = np.ones(10)
        denominator[0] = np.inf
        point, draws, valid = audit.slope_summary(
            numerator, denominator, np.tile(numerator, (3, 1)),
            np.tile(denominator, (3, 1)), np.ones(10, int))
        summary = audit.range_summary(point, draws, valid)
        self.assertIsNone(summary['point'])
        self.assertEqual(summary['invalid_draws'], 3)
        self.assertIsNone(summary['percentile_sensitivity_range'])

    def test_one_failed_draw_invalidates_whole_range(self):
        numerator = np.ones(10)
        denominator = np.ones(10)
        den_draws = np.ones((3, 10))
        den_draws[1, 3] = 0
        point, draws, valid = audit.slope_summary(
            numerator, denominator, np.ones((3, 10)), den_draws, np.ones(10, int))
        summary = audit.range_summary(point, draws, valid)
        self.assertEqual(summary['invalid_draws'], 1)
        self.assertIsNone(summary['percentile_sensitivity_range'])

    def test_reused_identity_cancels_across_target_and_donor_roles(self):
        # Post 0 contributes +3 as target and -3 as a reused donor. Moving it
        # between blocks must preserve the point and attach its net zero weight.
        num, _ = audit.block_contributions(
            np.array([0, 1]), np.array([[1], [0]]),
            np.array([3., 5.]), np.array([3., 5.]),
            np.array([[7.], [-3.]]), np.ones((2, 1)), np.array([0, 1]), 2)
        np.testing.assert_allclose(num[:, 0], [0., 12.])

    @staticmethod
    def fake_dataset():
        class FakePanel:
            V = np.full(100, 20.)
            cum0 = np.zeros((100, 145))

            def at(self, rows, ages):
                return rows[:, None].astype(float), np.zeros(len(rows)), rows.astype(float), np.ones(len(rows))

        p = FakePanel()
        dataset = {tag: (np.arange(start, start + 40), np.full(40, 8),
                         np.tile(np.arange(80, 100), (40, 1)))
                   for tag, start in [('treated', 0), ('placebo', 40)]}
        fitted = {'rank': SimpleNamespace(predict=lambda x: np.zeros(len(x)))}
        return p, dataset, fitted

    def test_tied_thresholds_preserve_nine_edges_and_empty_required_bins(self):
        p, dataset, fitted = self.fake_dataset()
        with patch.object(audit, 'predict', side_effect=lambda p, f, name, rows, ages: np.full(len(rows), 2.)):
            result, _ = audit.evaluate(p, fitted, dataset, np.zeros(100, int),
                                       np.zeros(100, int), np.zeros(100, int), 1, np.ones((3, 1)))
        self.assertEqual(len(result['standardization']['score_edges']), 9)
        stats = result['treated']['corrections']['log_gbm']['standardized_ratio_gradient']
        self.assertEqual(stats['score_bin_counts'][:5], [0] * 5)
        self.assertIsNone(stats['percentile_sensitivity_range'])

    def test_nonfinite_model_is_preserved_as_failure_without_aborting_others(self):
        p, dataset, fitted = self.fake_dataset()

        def forecast(p, fitted, name, rows, ages):
            return np.full(len(rows), np.inf if name == 'linear' else 2.)

        with patch.object(audit, 'predict', side_effect=forecast):
            result, _ = audit.evaluate(p, fitted, dataset, np.zeros(100, int),
                                       np.zeros(100, int), np.zeros(100, int), 1, np.ones((3, 1)))
        for tag in ('treated', 'placebo'):
            self.assertIn('poisson', result[tag]['corrections'])
            failure = result[tag]['corrections']['linear']
            self.assertIn('unsupported', json.dumps(failure))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'failure.json'
            audit.write(output, result)
            parsed = json.loads(output.read_text(encoding='utf-8'))
            self.assertIn('linear', parsed['treated']['corrections'])


if __name__ == '__main__':
    unittest.main()
