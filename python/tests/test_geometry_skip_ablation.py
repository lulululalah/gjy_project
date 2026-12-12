"""The ablation changes the head input without changing encoder initialization."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.model import create_model
from recognition.train import main
from recognition.train_scratch import SCRATCH_CONFIG, run


class GeometrySkipAblationTests(unittest.TestCase):
    def test_local_encoder_is_identical_and_head_width_changes(self):
        normalization = dict(feature_cols=np.arange(46), edge_attr_cols=np.arange(6))
        config = {**SCRATCH_CONFIG, 'local_only': True, 'preserve_local_geometry': True}
        torch.manual_seed(123)
        with_skip = create_model(normalization, config)
        torch.manual_seed(123)
        without_skip = create_model(normalization, {**config, 'preserve_local_geometry': False})
        self.assertEqual(with_skip.adapter[0].in_features, 110)
        self.assertEqual(without_skip.adapter[0].in_features, 64)
        self.assertEqual(sum(p.numel() for p in with_skip.parameters()), 299975)
        self.assertEqual(sum(p.numel() for p in without_skip.parameters()), 291143)
        for name, tensor in with_skip.encoder.state_dict().items():
            self.assertTrue(torch.equal(tensor, without_skip.encoder.state_dict()[name]), name)
        graph = Data(x=torch.randn(4, 46), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
                     edge_attr=torch.randn(3, 6))
        for model in [with_skip, without_skip]:
            logits = model.eval()(graph)
            self.assertEqual(logits.shape, (4, 3))
            self.assertTrue(torch.isfinite(logits).all())

    def test_cli_defaults_to_no_skip_and_can_reproduce_the_skip_comparison(self):
        for option, expected in [([], False), (['--no-geometry-skip'], False), (['--geometry-skip'], True)]:
            argv = ['train', '--from-scratch', '--local', '--output-dir', 'unused', *option]
            with patch.object(sys, 'argv', argv), patch('recognition.train_scratch.run') as train:
                main()
            kwargs = train.call_args.kwargs
            self.assertTrue(kwargs['local'])
            self.assertIs(kwargs['preserve_local_geometry'], expected)

    def test_ablation_cannot_be_silently_ignored_by_long_training(self):
        with patch.object(sys, 'argv', ['train', '--from-scratch', '--hours', '1', '--no-geometry-skip']), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

    def test_invalid_skip_type_is_rejected_before_creating_output(self):
        with self.assertRaisesRegex(ValueError, 'must be a boolean'):
            run(Path('unused'), preserve_local_geometry='false')


if __name__ == '__main__':
    unittest.main()
