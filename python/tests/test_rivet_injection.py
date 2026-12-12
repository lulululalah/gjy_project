"""Keep OCCT's OpenMP runtime out of the PyTorch test process."""
from pathlib import Path
import subprocess
import sys
import unittest


class RivetInjectionTests(unittest.TestCase):
    def run_case(self,name):
        script=Path(__file__).with_name('_rivet_geometry_cases.py')
        result=subprocess.run([sys.executable,'-B',str(script),'RivetGeometryCases.'+name],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout)

    def test_round_and_hexagonal_heads_are_attached_and_all_exposed_faces_are_labeled(self):
        self.run_case('test_round_and_hexagonal_heads_are_attached_and_all_exposed_faces_are_labeled')

    def test_other_components_and_existing_face_signatures_are_preserved(self):
        self.run_case('test_other_components_and_existing_face_signatures_are_preserved')

    def test_open_skin_rejects_independent_fasteners(self):
        self.run_case('test_open_skin_rejects_independent_fasteners')

    def test_open_main_wing_falls_back_to_closed_tail_exterior(self):
        self.run_case('test_open_main_wing_falls_back_to_closed_tail_exterior')


if __name__=='__main__':unittest.main()
