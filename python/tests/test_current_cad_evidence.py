"""Prevent resumed experiments from mixing checkpoints, topology or predictions."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cad.pipeline as experiment


class EvidenceIntegrityTests(unittest.TestCase):
    def test_native_fallback_timeout_is_recorded_as_failure(self):
        import subprocess
        from unittest.mock import mock_open
        log = experiment.ROOT/'surface.log'
        with patch.object(Path, 'open', mock_open()), \
             patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('test', 180)) as run:
            result = experiment.command(['test'], log, timeout=180)
        self.assertEqual(run.call_args.kwargs['timeout'], 180)
        self.assertEqual(result['returncode'], 124)
        self.assertEqual(result['timeout_seconds'], 180)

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

    def test_previous_two_pass_cache_is_rejected(self):
        with patch.object(Path, 'exists', return_value=True), \
             patch.object(Path, 'read_text', return_value='{"protocol_id":"raw-three-class-cad-v9-cosmetic-step-validated"}'):
            with self.assertRaisesRegex(ValueError, 'obsolete'):
                experiment.resolve_evidence_directory()

    def test_no_cosmetic_predictions_skip_matching(self):
        initial = pd.DataFrame(dict(face_id=[1,2], pred_label=[0,1]))
        mapping, selection = experiment.transfer_cosmetic('a', 'b', initial, 1, False)
        self.assertEqual(mapping, {})
        self.assertEqual(selection.pred_label.tolist(), [0])

    def test_transfer_selects_only_cosmetic_faces_after_renumbering(self):
        initial = pd.DataFrame(dict(face_id=[1,2,3], pred_label=[1,0,2]))
        with patch('geometry.measure.load_step'), patch('cad.rivets.mapped'), \
             patch('cad.rivets.face_signature'), patch('cad.rivets.bounds', return_value=(0,1)), \
             patch('cad.rivets.match_signatures', return_value=({3:1}, {})) as match:
            mapping, selection = experiment.transfer_cosmetic('a', 'b', initial, 2, False)
        self.assertEqual(list(match.call_args.args[0]), [3])
        self.assertEqual(mapping, {3:1})
        self.assertEqual(selection.pred_label.tolist(), [2,0])

    def test_transfer_on_rollback_preserves_ids_without_matching(self):
        initial = pd.DataFrame(dict(face_id=[1,2], pred_label=[1,2]))
        mapping, selection = experiment.transfer_cosmetic('a', 'b', initial, 2, True)
        self.assertEqual(mapping, {2:2})
        self.assertEqual(selection.pred_label.tolist(), [0,2])

    def test_ambiguous_transfer_cannot_select_a_new_target(self):
        initial = pd.DataFrame(dict(face_id=[1,2], pred_label=[2,2]))
        with patch('geometry.measure.load_step'), patch('cad.rivets.mapped'), \
             patch('cad.rivets.face_signature'), patch('cad.rivets.bounds', return_value=(0,1)), \
             patch('cad.rivets.match_signatures', return_value=({1:1,2:1}, {})):
            with self.assertRaisesRegex(ValueError, 'correspondence'):
                experiment.transfer_cosmetic('a', 'b', initial, 2, False)

    def record(self):
        return dict(checkpoint_sha256='selected',
            original=dict(path='source.step', sha256='source'),
            rivet_endpoint=dict(path='case/rivet.step', sha256='rivet'),
            final=dict(path='case/final.step', sha256='final'),
            original_predictions_sha256='pred0', mapping_sha256='mapping',
            operator_predictions_sha256='selection')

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
            with self.assertRaisesRegex(ValueError, 'face_mapping.json'):
                experiment.verify_completed_record(self.record(), 'selected')

    def test_unchanged_complete_chain_is_accepted(self):
        with patch.object(experiment, 'sha256', side_effect=['source','rivet','final','pred0','mapping','selection']):
            experiment.verify_completed_record(self.record(), 'selected')


if __name__ == '__main__':
    unittest.main()
