from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.graph import FaceGraphEncoder
from recognition.model import categorical_loss, create_model
from recognition.predict import create_bundle_model
from recognition.train_scratch import state_hash


class ExperimentRetirementTests(unittest.TestCase):
    def test_removed_cli_options_are_rejected(self):
        from recognition.train import main
        for flag in ['--compare-aggregation', '--compare-surface-balance']:
            with patch('sys.argv', ['train', '--from-scratch', '--local', flag]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    main()
            self.assertEqual(result.exception.code, 2)

    def test_plain_architecture_and_initialization_stay_unchanged(self):
        config = dict(hidden_dim=64, num_layers=4, adapter_dim=192, dropout=.1,
                      local_only=True, preserve_local_geometry=True, aggregation='add')
        torch.manual_seed(123)
        model = create_model(dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6)), config)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 302857)
        self.assertEqual(state_hash(model), 'fbb901f9a9c5d63269f8ba18a7074ce3ea2093298a48dc4e9298897e038ebe02')
        self.assertFalse(any('gate_' in key for key in model.state_dict()))

    def test_retired_gate_cannot_silently_load_as_plain(self):
        with self.assertRaisesRegex(ValueError, 'retired'):
            FaceGraphEncoder(48, 6, 64, neighbor_gate=True)
        stats = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6),
            model_architecture=np.array('three-class-mlp'), encoder_sharing=np.array('shared'),
            inference_mode=np.array('full'), hidden_dim=np.array(64), num_layers=np.array(4),
            adapter_dim=np.array(192), dropout=np.array(.1), neighbor_gate=np.array(True))
        manifest = dict(model_architecture='three-class-mlp', encoder_sharing='shared', decision='argmax')
        with self.assertRaisesRegex(ValueError, 'retired'):
            create_bundle_model(stats, manifest)

    def test_retired_loss_configuration_is_rejected(self):
        from torch_geometric.data import Data
        with self.assertRaisesRegex(ValueError, 'retired'):
            categorical_loss(torch.zeros(1, 3), Data(y=torch.tensor([2])),
                             torch.ones(3), dict(surface_subtype_balance=True))


if __name__ == '__main__':
    unittest.main()
