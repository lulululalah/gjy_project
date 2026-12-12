from pathlib import Path
from unittest.mock import patch
import sys
import unittest

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.train_scratch import (
    ACTIVE, SCRATCH_CONFIG, fit_normalization, fit_surface_area_scale, run, train_random_model,
)


class ScratchTrainingTests(unittest.TestCase):
    def test_normalization_fits_training_values_instead_of_loading_assets(self):
        features = pd.DataFrame({'a': [1., 3.], 'b': [2., 6.]})
        edges = np.array([[1.] * 6, [5.] * 6])
        with patch('recognition.train_scratch.infer_feature_columns', return_value=['a', 'b']), \
             patch('recognition.train_scratch.build_feature_frame', return_value=(features, ['a', 'b'])), \
             patch('recognition.train_scratch.collect_edge_attr_matrix', return_value=edges), \
             patch('numpy.load', side_effect=AssertionError('No saved normalization allowed')):
            result = fit_normalization(pd.DataFrame({'graph_id': [0, 0], 'id': [1, 2]}))
        np.testing.assert_allclose(result['mean'], [2., 4.])
        np.testing.assert_allclose(result['std'], [1.000001, 2.000001])
        np.testing.assert_allclose(result['edge_mean'], np.full(6, 3.))

    def test_repeated_face_ids_are_processed_within_their_own_aircraft(self):
        frame = pd.DataFrame({'graph_id': [0, 0, 1, 1], 'id': [1, 2, 1, 2],
                              'value': [1., 3., 5., 7.]})
        def local_features(group, columns):
            self.assertEqual(group.graph_id.nunique(), 1)
            self.assertFalse(group.id.duplicated().any())
            return pd.DataFrame({'value': group.value}), columns
        with patch('recognition.train_scratch.infer_feature_columns', return_value=['value']), \
             patch('recognition.train_scratch.build_feature_frame', side_effect=local_features) as build, \
             patch('recognition.train_scratch.collect_edge_attr_matrix', return_value=np.empty((0, 6))):
            result = fit_normalization(frame)
        self.assertEqual(build.call_count, 2)
        np.testing.assert_allclose(result['mean'], [4.])

    def test_all_parameters_train_without_loading_weights_or_teacher_targets(self):
        graph = Data(
            x=torch.randn(3, 48), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            edge_attr=torch.randn(4, 6), y=torch.tensor([0, 1, 2]),
            target_mask=torch.ones(3, dtype=torch.bool),
            normalized_area=torch.zeros(3), shared_boundary_ratio=torch.ones(3),
            smooth_component_normalized_area=torch.zeros(3), smooth_component_face_count=torch.ones(3),
        )
        normalization = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6))
        config = {**SCRATCH_CONFIG, 'epochs': 2, 'hidden_dim': 8, 'adapter_dim': 12,
                  'surface_area_scale': .001}
        with patch('torch.load', side_effect=AssertionError('No pretrained checkpoint allowed')), \
             patch.object(torch.nn.Module, 'load_state_dict', side_effect=AssertionError('No pretrained state allowed')), \
             patch('torch.save'), patch.object(pd.DataFrame, 'to_csv'), patch('numpy.savez_compressed'), \
             patch('recognition.train_scratch.save_json'), patch('recognition.train_scratch.sha256', return_value='saved'):
            result = train_random_model([graph], normalization, Path('unused'), torch.device('cpu'), config)
        self.assertFalse(result['pretrained_weights_loaded'])
        self.assertFalse(result['teacher_used'])
        self.assertTrue(result['all_encoder_parameters_trainable'])
        self.assertNotEqual(result['initial_state_sha256'], result['final_state_sha256'])
        self.assertEqual(result['optimizer_updates'], 2)

    def test_official_or_existing_output_is_rejected_before_training(self):
        for path in [ACTIVE, ACTIVE/'new_scratch']:
            with self.assertRaisesRegex(ValueError, 'official model bundle'):
                run(path, smoke=True)
        with self.assertRaises(FileExistsError):
            run(Path.cwd(), smoke=True)

    def test_surface_area_scale_uses_only_positive_training_surfaces(self):
        frame = pd.DataFrame({'label': [0, 1, 2, 2], 'area': [10000., 10000., 1., 3.],
                              'normalizationScale': [1., 1., .1, .1]})
        self.assertAlmostEqual(fit_surface_area_scale(frame), .029)
        self.assertAlmostEqual(fit_surface_area_scale(frame, .99), .0298)
        for quantile in [0., 1., float('nan')]:
            with self.assertRaises(ValueError):
                fit_surface_area_scale(frame, quantile)
        with self.assertRaises(ValueError):
            fit_surface_area_scale(frame[frame.label == 0])
        frame.loc[2, 'area'] = float('nan')
        with self.assertRaises(ValueError):
            fit_surface_area_scale(frame)


if __name__ == '__main__':
    unittest.main()
