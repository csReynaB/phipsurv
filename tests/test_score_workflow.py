"""Input contracts and frozen-model checks for the new score workflow."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from phipsurv.io.data_handler import Config, OligosHandler
from phipsurv.score.model import (ScoreSettings, StabilityScore, fit_score,
                                 predict_score, transform_peptides)
from phipsurv.score.reference import export_phipsurv_validation
from phipsurv.score.run import compare_external_scores


class ScoreWorkflowTests(unittest.TestCase):
    def _config(self, folder, data, **extra):
        path = folder / "config.yaml"
        metadata = folder / "metadata.csv"
        pd.DataFrame({"SampleName": ["s1", "s2"], "group_test": [0, 1]}).to_csv(
            metadata, index=False)
        values = {"data_input": str(data), "metadata_input": str(metadata),
                  "group_tests": ["control", "case"], "data_input_mode": "sample-files",
                  **extra}
        path.write_text(yaml.safe_dump(values))
        return Config(path)

    def test_per_sample_enrichment_lists_match_binary_union(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            pd.DataFrame({"ID": ["pep_a", "pep_b"]}).to_csv(
                folder / "s1_enriched.csv", index=False)
            pd.DataFrame({"ID": ["pep_b", "pep_c"]}).to_csv(
                folder / "s2_enriched.csv", index=False)
            cfg = self._config(folder, folder, sample_file_patterns=["*_enriched.csv"],
                               sample_name_regex="^(?P<sample>.+)_enriched$")
            x = OligosHandler(cfg).get_oligos_df()
            self.assertEqual(list(x.index), ["s1", "s2"])
            self.assertEqual(x.loc["s1"].to_dict(), {"pep_a": 1, "pep_b": 1, "pep_c": 0})
            self.assertEqual(x.loc["s2"].to_dict(), {"pep_a": 0, "pep_b": 1, "pep_c": 1})

    def test_complete_numeric_tables_and_log2_transform(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            pd.DataFrame({"ID": ["a", "b"], "FC": [2., 1.]}).to_csv(
                folder / "s1.csv", index=False)
            pd.DataFrame({"ID": ["a", "b"], "FC": [4., .5]}).to_csv(
                folder / "s2.csv", index=False)
            cfg = self._config(folder, folder, sample_file_patterns=["s?.csv"],
                               sample_file_value_column="FC")
            x = OligosHandler(cfg).get_oligos_df()
            z = transform_peptides(x, ScoreSettings(representation="raw_fold_change"))
            np.testing.assert_allclose(z.loc["s2"].to_numpy(), [2., -1.])
            pd.DataFrame({"ID": ["a"], "FC": [4.]}).to_csv(folder / "s2.csv", index=False)
            with self.assertRaisesRegex(ValueError, "unequal peptide panels"):
                OligosHandler(cfg).get_oligos_df()

    def test_frozen_prediction_does_not_read_external_outcomes(self):
        rng = np.random.default_rng(42)
        n = 36
        x = pd.DataFrame(rng.binomial(1, .4, (n, 8)),
                         index=[f"p{i:02d}" for i in range(n)],
                         columns=[f"pep_{i}" for i in range(8)])
        event = np.r_[np.ones(n // 2, dtype=int), np.zeros(n // 2, dtype=int)]
        time = np.r_[rng.uniform(1, 7, n // 2), rng.uniform(5, 15, n // 2)]
        meta = pd.DataFrame({"time": time, "event": event,
                             "AFP": rng.uniform(1, 200, n)}, index=x.index)
        settings = ScoreSettings(top_each=2, inner_folds=3, outer_folds=3,
                                 repeats=1, clinical=(("AFP", "log1p"),))
        fitted = fit_score(x.iloc[:30], meta.iloc[:30], settings,
                           "peptide", "time", "event", 42)
        predicted = predict_score(fitted, x.iloc[30:], meta.iloc[30:])
        changed = meta.iloc[30:].copy()
        changed["time"] = 1000
        changed["event"] = 1 - changed["event"]
        second = predict_score(fitted, x.iloc[30:], changed)
        np.testing.assert_allclose(predicted.score, second.score)
        self.assertTrue(np.isfinite(predicted.score).all())
        with self.assertRaisesRegex(ValueError, "lacks"):
            predict_score(fitted, x.iloc[30:].drop(columns=fitted.peptide_features[0]),
                          changed)

    def test_external_benchmark_rejects_mismatched_patients(self):
        from sksurv.util import Surv

        y = Surv.from_arrays([True, False], [2., 4.])
        ours = pd.DataFrame({"score": [1., 0.]}, index=["a", "b"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.csv"
            pd.DataFrame({"sample_id": ["a", "c"], "score": [1., 0.]}).to_csv(
                path, index=False)
            with self.assertRaisesRegex(ValueError, "exactly"):
                compare_external_scores(y, y, ours, path, 3., 1)

    def test_frozen_stability_model_scores_unlabelled_patients(self):
        x = pd.DataFrame({"a": [1, 0], "b": [0, 1]}, index=["first", "second"])
        model = StabilityScore(ScoreSettings(), {"a": -2., "b": 1.},
                               mean=-.5, sd=1.5, cutoff=0.)
        scored = predict_score(model, x, pd.DataFrame(index=x.index))
        np.testing.assert_allclose(scored.score.to_numpy(), [-1., 1.])
        self.assertEqual(scored.risk_group.to_list(), ["low", "high"])

    def test_existing_phipsurv_validation_export_keeps_patient_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            record = {"risk_scores_test": pd.Series([.9, -.4], index=["G2", "G1"])}
            joblib.dump(record, path / "validation.joblib")
            result = export_phipsurv_validation(path / "validation.joblib",
                                                path / "external.csv")
            self.assertEqual(result.sample_id.to_list(), ["G2", "G1"])
            pd.testing.assert_frame_equal(result, pd.read_csv(path / "external.csv"))


if __name__ == "__main__":
    unittest.main()
