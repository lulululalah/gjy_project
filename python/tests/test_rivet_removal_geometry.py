"""Run real STEP/CLI regression cases outside the PyTorch process."""
from pathlib import Path
import subprocess
import sys
import unittest


class RivetRemovalTests(unittest.TestCase):
    def run_case(self, name):
        result = subprocess.run(
            [sys.executable, '-B', str(Path(__file__).with_name('_rivet_removal_geometry_cases.py')),
             'RivetRemovalGeometryCases.' + name],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_round_and_hexagonal_rivets_restore_closed_host(self):
        self.run_case('test_round_and_hexagonal_rivets_restore_closed_host')

    def test_unselected_rivet_and_unrelated_component_survive(self):
        self.run_case('test_unselected_rivet_and_unrelated_component_survive')

    def test_translated_spline_host_survives_step_roundtrip(self):
        self.run_case('test_translated_spline_host_survives_step_roundtrip')

    def test_incomplete_prediction_csv_is_rejected(self):
        self.run_case('test_incomplete_prediction_csv_is_rejected')

    def test_fully_selected_small_solid_can_be_removed(self):
        self.run_case('test_fully_selected_small_solid_can_be_removed')

    def test_partial_prediction_does_not_expand_onto_background_faces(self):
        self.run_case('test_partial_prediction_does_not_expand_onto_background_faces')

    def test_validator_rejects_loss_of_an_unrelated_component(self):
        self.run_case('test_validator_rejects_loss_of_an_unrelated_component')


if __name__ == '__main__':
    unittest.main()
