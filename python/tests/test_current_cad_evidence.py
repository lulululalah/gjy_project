"""Prevent resumed experiments from mixing checkpoints, topology or predictions."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cad.pipeline as experiment


class EvidenceIntegrityTests(unittest.TestCase):
    def test_current_active_cad_evidence_is_selected(self):
        import json
        active = json.dumps(dict(protocol_id=experiment.PROTOCOL_ID,
                                 evidence_dir='results/corrected_operator'))
        with patch.object(Path, 'exists', return_value=True), patch.object(Path, 'read_text', return_value=active):
            selected = experiment.resolve_evidence_directory()
        self.assertEqual(selected, (experiment.ROOT/'results/corrected_operator').resolve())

    def test_active_evidence_cannot_escape_results(self):
        import json
        active = json.dumps(dict(protocol_id=experiment.PROTOCOL_ID, evidence_dir='src'))
        with patch.object(Path, 'exists', return_value=True), patch.object(Path, 'read_text', return_value=active):
            with self.assertRaisesRegex(ValueError, 'remain under results'):
                experiment.resolve_evidence_directory()

    def test_explicit_evidence_directory_overrides_active_manifest(self):
        selected = experiment.ROOT/'results/explicit_replay'
        with patch.object(Path, 'read_text') as read:
            self.assertEqual(experiment.resolve_evidence_directory(selected), selected.resolve())
        read.assert_not_called()

    def test_cad_reads_formal_predictions_without_a_results_mirror(self):
        test = pd.DataFrame(dict(model_name=['a.step'], id=[1], label=[2]))
        predictions = pd.DataFrame(dict(model_name=['a.step'], face_id=[1],
                                        true_label=[2], pred_label=[2]))
        with patch.object(experiment.pd, 'read_csv', side_effect=[test, predictions]) as read:
            actual = experiment.load_formal_predictions(dict(test_csv='test.csv'))
        self.assertIs(actual, predictions)
        self.assertEqual([call.args[0] for call in read.call_args_list],
                         [experiment.BUNDLE/'test.csv', experiment.BUNDLE/'evaluation/predictions.csv'])

    def test_formal_prediction_truth_must_match_the_test_data(self):
        test = pd.DataFrame(dict(model_name=['a.step'], id=[1], label=[2]))
        predictions = pd.DataFrame(dict(model_name=['a.step'], face_id=[1],
                                        true_label=[0], pred_label=[0]))
        with patch.object(experiment.pd, 'read_csv', side_effect=[test, predictions]):
            with self.assertRaisesRegex(ValueError, 'truth labels'):
                experiment.load_formal_predictions(dict(test_csv='test.csv'))

    def record(self):
        return dict(checkpoint_sha256='selected',
            original=dict(path='source.step', sha256='source'),
            rivet_endpoint=dict(path='case/rivet.step', sha256='rivet'),
            final=dict(path='case/final.step', sha256='final'),
            original_predictions_sha256='pred0', intermediate_predictions_sha256='pred1',
            intermediate_features_sha256='features1')

    def test_another_checkpoint_is_rejected_before_reading_cache(self):
        with patch.object(experiment, 'sha256') as digest:
            with self.assertRaisesRegex(ValueError, 'another checkpoint'):
                experiment.verify_completed_record(self.record(), 'different')
        digest.assert_not_called()

    def test_changed_intermediate_topology_is_rejected(self):
        with patch.object(experiment, 'sha256', side_effect=['source', 'changed']):
            with self.assertRaisesRegex(ValueError, 'rivet_endpoint'):
                experiment.verify_completed_record(self.record(), 'selected')

    def test_another_detector_build_is_rejected_before_reading_cache(self):
        record = dict(self.record(), detector_sha256='old-operator')
        with patch.object(experiment, 'sha256') as digest:
            with self.assertRaisesRegex(ValueError, 'another Detector build'):
                experiment.verify_completed_record(record, 'selected', 'fixed-operator')
        digest.assert_not_called()

    def test_changed_predictions_are_rejected_even_when_step_files_match(self):
        with patch.object(experiment, 'sha256', side_effect=['source','rivet','final','pred0','changed']):
            with self.assertRaisesRegex(ValueError, 'intermediate.pred.csv'):
                experiment.verify_completed_record(self.record(), 'selected')

    def test_unchanged_complete_chain_is_accepted(self):
        with patch.object(experiment, 'sha256', side_effect=['source','rivet','final','pred0','pred1','features1']):
            experiment.verify_completed_record(self.record(), 'selected')


if __name__ == '__main__':
    unittest.main()
