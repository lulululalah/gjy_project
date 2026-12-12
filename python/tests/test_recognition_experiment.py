import sys
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.predict import compute_metrics, validate_datasets, validate_predictions
from recognition.predict import canonical_model as canonical_name


class RecognitionBundleContractTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"graph_id": [1, 1], "model_name": ["train.step"] * 2,
                                   "id": [1, 2], "label": [0, 1]})
        self.test = pd.DataFrame({"graph_id": [0, 0, 0], "model_name": ["test.step"] * 3,
                                  "id": [1, 2, 3], "label": [0, 1, 2]})
        self.predictions = pd.DataFrame({"model_name": ["test.step"] * 3, "face_id": [3, 1, 2],
                                        "true_label": [2, 0, 1], "raw_label": [2, 0, 1],
                                        "pred_label": [2, 0, 1]})

    def test_prediction_alignment_uses_aircraft_and_face_identity_not_row_order(self):
        validate_datasets(self.train, self.test)
        validate_predictions(self.test, self.predictions)

    def test_duplicate_or_missing_prediction_faces_are_rejected(self):
        for frame in (pd.concat([self.predictions, self.predictions.iloc[:1]]), self.predictions.iloc[:2]):
            with self.assertRaises(ValueError):
                validate_predictions(self.test, frame)

    def test_wrong_truth_and_cross_target_relabelling_are_rejected(self):
        wrong_truth = self.predictions.copy()
        wrong_truth.loc[0, "true_label"] = 0
        with self.assertRaisesRegex(ValueError, "truth labels differ"):
            validate_predictions(self.test, wrong_truth)
        wrong_target = self.predictions.copy()
        wrong_target.loc[0, "pred_label"] = 1
        with self.assertRaisesRegex(ValueError, "raw GNN"):
            validate_predictions(self.test, wrong_target)

    def test_aircraft_overlap_is_rejected_even_with_a_decal_suffix(self):
        overlapping = self.test.assign(model_name="train_decals.step")
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_datasets(self.train, overlapping)

    def test_duplicate_faces_and_multiple_aircraft_per_graph_are_rejected(self):
        duplicate = pd.concat([self.test, self.test.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_datasets(self.train, duplicate)
        mixed = self.test.copy()
        mixed.loc[0, "model_name"] = "another.step"
        with self.assertRaisesRegex(ValueError, "one aircraft"):
            validate_datasets(self.train, mixed)

    def test_three_class_metrics_match_hand_counted_confusion(self):
        rows, summary = compute_metrics([0, 0, 0, 1, 1, 2, 2], [0, 1, 2, 1, 0, 2, 2])
        self.assertEqual(summary["confusion"], [[1, 1, 1], [1, 1, 0], [0, 0, 2]])
        self.assertEqual([r["support"] for r in rows], [3, 2, 2])
        self.assertEqual(summary["background_fp"], 2)
        self.assertAlmostEqual(summary["rivet_f1"], 0.5)
        self.assertAlmostEqual(summary["surface_feature_f1"], 0.8)
        self.assertAlmostEqual(summary["foreground_macro_f1"], 0.65)

    def test_segmented_inputs_and_predictions_share_one_aircraft_name(self):
        self.assertEqual(canonical_name("aircraft_decals.features.csv"), "aircraft")
        self.assertEqual(canonical_name("aircraft.pred.csv"), "aircraft")
        self.assertEqual(canonical_name("aircraft_decals.step.csv"), "aircraft")

class WorkflowCommandTests(unittest.TestCase):
    def test_dispatch_preserves_predict_options_and_exit_status(self):
        import main as workflow
        from types import SimpleNamespace
        from unittest.mock import Mock
        entry = Mock(return_value=7)
        with patch.object(sys, 'argv', ['main.py', 'predict', '--verify-only']), patch.object(workflow.importlib, 'import_module', return_value=SimpleNamespace(main=entry)) as load:
            self.assertEqual(workflow.main(), 7)
            self.assertEqual(sys.argv, ['main.py predict', '--verify-only'])
        load.assert_called_once_with('recognition.predict')
        entry.assert_called_once_with()

    def test_unknown_command_fails_before_loading_a_model(self):
        import main as workflow
        import contextlib,io
        with patch.object(sys, 'argv', ['main.py', 'old-dual-head']), patch.object(workflow.importlib, 'import_module') as load, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                workflow.main()
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
