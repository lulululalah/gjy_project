import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.model import BASE_CONFIG as CONFIG, categorical_loss, create_model
from recognition.predict import bundle_decision, create_bundle_model


class ImprovedThreeClassTests(unittest.TestCase):
    def graph(self, labels):
        count = len(labels)
        return SimpleNamespace(y=torch.tensor(labels), normalized_area=torch.zeros(count),
            shared_boundary_ratio=torch.ones(count), smooth_component_normalized_area=torch.zeros(count),
            smooth_component_face_count=torch.ones(count), target_mask=torch.ones(count, dtype=torch.bool))

    def test_background_rivet_cost_penalizes_false_positive(self):
        graph = self.graph([0])
        logits = torch.tensor([[0., 3., 0.]], requires_grad=True)
        base = categorical_loss(logits, graph, torch.ones(3), {**CONFIG, 'background_rivet_penalty': 0.})
        risk = categorical_loss(logits, graph, torch.ones(3))
        self.assertGreater(float(risk.detach()), float(base.detach()))
        risk.backward()
        self.assertGreater(float(logits.grad[0, 1]), 0.)

    def test_background_penalties_do_not_penalize_true_targets(self):
        logits = torch.tensor([[0., 3., 0.], [0., 0., 3.]])
        loss = categorical_loss(logits, self.graph([1, 2]), torch.ones(3))
        torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])))

    def test_mask_ignores_unsupervised_faces(self):
        graph = self.graph([1, 0])
        graph.target_mask[1] = False
        logits = torch.tensor([[0., 3., 0.], [0., 20., 0.]])
        torch.testing.assert_close(categorical_loss(logits, graph, torch.ones(3)),
            categorical_loss(logits[:1], self.graph([1]), torch.ones(3)))

    def test_surface_false_positive_cost_covers_small_background_and_grows_with_area(self):
        config = {**CONFIG, 'host_surface_penalty': 0., 'background_surface_penalty': 1.,
                  'surface_area_penalty': 2., 'surface_area_scale': .001}
        graph = self.graph([0])
        logits = torch.tensor([[0., 0., 3.]], requires_grad=True)
        small = categorical_loss(logits, graph, torch.ones(3), config)
        baseline = categorical_loss(logits, graph, torch.ones(3), CONFIG)
        self.assertGreater(float(small.detach()), float(baseline.detach()))
        graph.normalized_area[0] = .2
        large = categorical_loss(logits, graph, torch.ones(3), config)
        self.assertGreater(float(large.detach()), float(small.detach()))
        large.backward()
        self.assertGreater(float(logits.grad[0, 2]), 0.)

    def test_surface_area_cost_preserves_true_targets_and_is_finite_for_confident_errors(self):
        config = {**CONFIG, 'background_surface_penalty': 1.,
                  'surface_area_penalty': 2., 'surface_area_scale': .001}
        graph = self.graph([1, 2])
        graph.normalized_area[:] = 1.
        logits = torch.tensor([[0., 3., 0.], [0., 0., 3.]])
        torch.testing.assert_close(categorical_loss(logits, graph, torch.ones(3), config),
                                  categorical_loss(logits, graph, torch.ones(3), CONFIG))
        extreme = torch.tensor([[-1000., -1000., 1000.]], requires_grad=True)
        loss = categorical_loss(extreme, self.graph([0]), torch.ones(3), config)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(extreme.grad).all())
        self.assertGreater(float(extreme.grad[0, 2]), 0.)

    def test_surface_area_cost_rejects_invalid_configuration(self):
        for values in [{'surface_area_scale': 0.}, {'background_surface_penalty': -1.},
                       {'surface_area_penalty': float('nan')}]:
            config = {**CONFIG, 'background_surface_penalty': 1.,
                      'surface_area_scale': .001, **values}
            with self.assertRaises(ValueError):
                categorical_loss(torch.zeros(1, 3), self.graph([0]), torch.ones(3), config)

    def test_large_area_only_cost_is_zero_below_scale_and_penalizes_large_background(self):
        config = {**CONFIG, 'host_surface_penalty': 0., 'background_surface_penalty': 0.,
                  'surface_area_penalty': 2., 'surface_area_scale': .003,
                  'large_surface_area_only': True}
        baseline = {**config, 'surface_area_penalty': 0.}
        logits = torch.tensor([[0., 0., 3.]], requires_grad=True)
        graph = self.graph([0])
        for area in [0., .0002, .003]:
            graph.normalized_area[0] = area
            torch.testing.assert_close(categorical_loss(logits, graph, torch.ones(3), config),
                                      categorical_loss(logits, graph, torch.ones(3), baseline))
        graph.normalized_area[0] = .2
        large = categorical_loss(logits, graph, torch.ones(3), config)
        self.assertGreater(float(large.detach()), float(
            categorical_loss(logits, graph, torch.ones(3), baseline).detach()))
        large.backward()
        self.assertGreater(float(logits.grad[0, 2]), 0.)

    def test_large_area_only_cost_preserves_large_true_surface_targets(self):
        config = {**CONFIG, 'host_surface_penalty': 0., 'background_surface_penalty': 0.,
                  'surface_area_penalty': 2., 'surface_area_scale': .003,
                  'large_surface_area_only': True}
        graph = self.graph([2])
        graph.normalized_area[0] = .2
        logits = torch.tensor([[0., 0., 3.]])
        torch.testing.assert_close(categorical_loss(logits, graph, torch.ones(3), config),
                                  torch.nn.functional.cross_entropy(logits, graph.y))

    def test_single_head_has_three_jointly_normalized_outputs(self):
        model = create_model(dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6)),
                             {**CONFIG, 'hidden_dim': 8, 'adapter_dim': 12})
        graph = Data(x=torch.randn(3, 48), edge_index=torch.tensor([[0, 1], [1, 0]]), edge_attr=torch.randn(2, 6))
        probability = model(graph).softmax(1)
        self.assertEqual(tuple(probability.shape), (3, 3))
        torch.testing.assert_close(probability.sum(1), torch.ones(3))
        self.assertFalse(any('rivet_' in key or 'surface_' in key for key in model.state_dict()))

    def test_deployed_categorical_decision_uses_argmax_without_binary_thresholds(self):
        stats = dict(model_architecture=np.array('three-class-mlp'))
        logits = torch.log(torch.tensor([[.2, .6, .2], [.1, .1, .8]]))
        labels, probability = bundle_decision(logits, stats)
        self.assertEqual(labels.tolist(), [1, 2])
        torch.testing.assert_close(probability.sum(1), torch.ones(2))

    def test_deployed_loader_preserves_student_keys_and_encoder_width(self):
        normalization = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6))
        config = {**CONFIG, 'hidden_dim': 8, 'adapter_dim': 12}
        original = create_model(normalization, config)
        stats = {**normalization, 'model_architecture': np.array('three-class-mlp'),
            'encoder_sharing': np.array('shared'), 'inference_mode': np.array('full'),
            'hidden_dim': np.array(8), 'num_layers': np.array(4), 'adapter_dim': np.array(12), 'dropout': np.array(.1)}
        manifest = dict(model_architecture='three-class-mlp', encoder_sharing='shared', decision='argmax')
        restored = create_bundle_model(stats, manifest)
        restored.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(restored.encoder.convs[0].out_channels, 8)
        with self.assertRaises(ValueError):
            create_bundle_model(stats, {**manifest, 'model_architecture': 'dual-head'})

    def test_local_geometry_reaches_the_same_single_classification_head(self):
        normalization = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6))
        config = {**CONFIG, 'hidden_dim': 8, 'adapter_dim': 12, 'preserve_local_geometry': True}
        model = create_model(normalization, config)
        graph = Data(x=torch.randn(3, 48), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     edge_attr=torch.randn(2, 6))
        received = []
        handle = model.adapter[0].register_forward_pre_hook(lambda module, args: received.append(args[0]))
        output = model(graph)
        handle.remove()
        self.assertEqual(tuple(output.shape), (3, 3))
        torch.testing.assert_close(received[0][:, -48:], graph.x)
        stats = {**normalization, 'model_architecture': np.array('three-class-mlp'),
                 'encoder_sharing': np.array('shared'), 'inference_mode': np.array('full'),
                 'hidden_dim': np.array(8), 'num_layers': np.array(4), 'adapter_dim': np.array(12),
                 'dropout': np.array(.1), 'preserve_local_geometry': np.array(True)}
        restored = create_bundle_model(stats, dict(model_architecture='three-class-mlp',
                                                   encoder_sharing='shared', decision='argmax'))
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(restored.preserve_local_geometry)


if __name__ == '__main__':
    unittest.main()
