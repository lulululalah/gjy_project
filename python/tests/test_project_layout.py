"""Reorganized entry points and formal-bundle path bindings remain usable."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))


class ProjectLayoutTests(unittest.TestCase):
    def test_moved_commands_resolve_to_callable_entry_points(self):
        from main import COMMANDS
        for name in ['verify-data', 'labels-init', 'labels-apply', 'pick-face', 'select-host']:
            module, function, _ = COMMANDS[name]
            with self.subTest(command=name):
                self.assertTrue(callable(getattr(importlib.import_module(module), function)))

    def test_verifier_help_is_read_only_and_uses_stable_entry(self):
        result = subprocess.run(
            [sys.executable, '-B', str(ROOT / 'python/main.py'), 'verify-data', '--help'],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Read-only verification', result.stdout)
        self.assertNotIn('VERIFIED 100', result.stdout)

    def test_formal_configuration_and_evaluation_use_same_input_bindings(self):
        from recognition.predict import sha256
        bundle = ROOT / 'model/final_detection_model'
        manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
        summary = json.loads((bundle / 'evaluation/summary.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['input_sha256'], summary['input_sha256'])
        self.assertTrue((bundle / manifest['training_record']).is_file())
        for relative, expected in manifest['input_sha256'].items():
            with self.subTest(path=relative):
                self.assertEqual(sha256(bundle / relative), expected)


if __name__ == '__main__':
    unittest.main()
